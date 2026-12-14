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
from mindie_agent.sim.hub.hardware_env import decode_hccl_expansion_mode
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

_ORACLE = Path(os.environ.get("MINDIE_GLM53_ORACLE") or "glm53_oracle/glm53_flash_u133_ordered_silicon.json.gz")
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_MODEL = "glm-5.3-flash"
_TIERS = {"TS": 90, "STR": 66, "NGP": 3}
_GROUPS = ("A3-W8A8-BF16KV", "A3-W8A8-C8KV", "A5-MXFP8-BF16KV", "A5-MXFP8-C8KV", "A5-MXFP8-MEGAMOE")
_TRACKS = ("RC1", "NIGHTLY")
_DRAFT_PREFIXES = ("draft", "mtp", "dflash", "eagle", "dspark")
# Official checkpoint quant_model_description.json FLOAT exclusions:
# - Eco-Tech W8A8 (orig_keys=113454) & MXFP8 (orig_keys=76113): KDA, Indexer, kv_b_proj stay FLOAT.
# - FlagRelease W8A8 (orig_keys=113358): all self_attn (KDA + DSA + Indexer) stay FLOAT.
_ECOTECH_FLOAT_EXCLUSIONS = ("kda", "indexer", "mla_absorb")
_FLAGRELEASE_FLOAT_EXCLUSIONS = ("kda", "indexer", "mla", "mla_absorb")
_FLAGRELEASE_ORIG_KEYS = 113358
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
    if sha is None:
        valid_sha = entry["tier"] == "NGP"
    else:
        valid_sha = re.fullmatch(r"[0-9a-f]{40}", sha) is not None and sha.startswith(revision)
    if not valid_sha or meta.get("vllm_ascend_git_sha") not in {None, sha}:
        raise ValueError(f"vllm_ascend_git_sha {sha!r} conflicts with {pin.value}")
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    if meta.get("cann_version") not in {None, cann}:
        raise ValueError(f"capture CANN version conflicts with {pin.value}: {meta['cann_version']!r}")
    return pin, label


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


def _quant_group_and_options(entry: Entry, meta: _OPTIONS, argv: _OPTIONS) -> tuple[_OPTIONS, str]:
    evidence = str(entry.get("effective_quant_verified") or "").upper()
    requested = str(entry.get("quant_requested") or "").upper()
    kv_requested = str(entry.get("kv_dtype_requested") or "").lower()
    kvflag = argv.get("kv-cache-dtype")
    if kvflag in {"int8", "c8"} or (kvflag in {None, "auto"} and kv_requested == "int8"):
        kv = "int8"
    elif kvflag in {"fp8", "fp8_e4m3"} or (kvflag in {None, "auto"} and kv_requested.startswith("fp8")):
        kv = "fp8_e4m3"
    elif kvflag in {None, "auto", "bf16", "bfloat16"} and kv_requested in {"", "none", "bf16", "bfloat16"}:
        kv = "bf16"
    else:
        raise ValueError(f"unsupported captured KV dtype: {kvflag!r} / {kv_requested}")

    index = _json_option(argv, "attention-config").get("indexer_kv_dtype")
    if index is None and any(tag in evidence for tag in ("INT8_INDEXER", "C8_INT8_KV_AND_INDEXER", "POOLKEYINDEXER INT8")):
        index = "int8"
    if index == "fp8":
        index = "fp8_e4m3"

    scaling = _record(meta.get("scaling_receipt"))
    trimmed = _record(scaling.get("quant_model_description_trimmed"))
    orig_keys = trimmed.get("orig_keys")
    extra_exclusions = (
        _FLAGRELEASE_FLOAT_EXCLUSIONS
        if orig_keys == _FLAGRELEASE_ORIG_KEYS
        else _ECOTECH_FLOAT_EXCLUSIONS
    )

    is_a5 = "950" in str(entry.get("hw_sku") or "")
    if "MXFP8" in evidence or "MXFP8" in requested or (is_a5 and "E4M3" in evidence):
        recipe_name = "w8a8_mxfp8"
        if kv == "int8":
            group = "A5-MXFP8-C8KV"
        elif "MEGAMOE" in entry["pool_entry_id"].upper():
            group = "A5-MXFP8-MEGAMOE"
        else:
            group = "A5-MXFP8-BF16KV"
    elif "W8A8" in evidence or "W8A8" in requested:
        recipe_name = "w8a8c8" if kv == "int8" else "w8a8_dynamic"
        group = "A3-W8A8-C8KV" if kv == "int8" else "A3-W8A8-BF16KV"
    else:
        raise ValueError(f"unsupported captured quantization: {requested} / {evidence}")

    recipe = parse_quant_recipe(recipe_name).spec
    exclusions = tuple(
        item for item in dict.fromkeys((*recipe.exclusions, *extra_exclusions))
        if item != "mtp"
    )
    quant: DeclarationValue = plain_json_object(replace(
        recipe, exclusions=exclusions,
    ).to_dict())
    options: _OPTIONS = {"quant": quant, "kv_cache_dtype": kv}
    if index is not None:
        options["indexer_kv_dtype"] = index
    return options, group


def _capture_arguments(meta: _OPTIONS) -> _OPTIONS:
    runtime = _record(meta.get("effective_runtime_config"))
    return _serve_options(meta.get("serve_argv") or runtime.get("d_argv") or meta.get("d_argv"))


def _explicit_hccl_expansion(meta: _OPTIONS, sku: str) -> tuple[str, bool, str] | None:
    """Extract explicit HCCL_OP_EXPANSION_MODE / HcclCommConfig.hcclOpExpansionMode provenance."""
    arch = "A5" if "950" in sku else ("A3" if "936" in sku or "938" in sku else "A2")
    runtime = _record(meta.get("effective_runtime_config"))
    sources: tuple[tuple[str, _OPTIONS], ...] = (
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


def bind_capture_runtime(case: Case, meta: _OPTIONS, pin: StackReleasePin) -> Case:
    argv = _capture_arguments(meta)
    runtime = case.runtime
    environment = replace(runtime.environment_declaration, cann_version=STAGE_E_OFFICIAL_TRACK_PINS[pin])
    explicit_hccl = _explicit_hccl_expansion(meta, case.machine.sku)
    if explicit_hccl is not None:
        environment = replace(environment, expansion_mode=explicit_hccl[0])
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


def _positive_input(
    entry: Entry, meta: _OPTIONS, pin: StackReleasePin, record: Record,
) -> tuple[_OPTIONS, StepRequest, str]:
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
    quant_opts, quant_group = _quant_group_and_options(entry, meta, argv)
    options: _OPTIONS = {
        "tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "dcp": dcp, "ep": ep,
        "prompt_tokens": prompt, "output_tokens": max_tokens, "concurrency": concurrency,
        "admission_mode": _PROBE,
        "stack_version": pin.value,
        "layers": entry["verified_layer_count"],
        "n_routed_experts": scaling["scaled_experts"],
        "num_experts_per_tok": scaling["top_k_preserved"],
        "multistream_overlap_shared_expert": False,
        **quant_opts,
    }
    if pp > 1 and scaling.get("pp_layer_partition"):
        partition = scaling["pp_layer_partition"]
        options["pp_layer_partition"] = partition
        if isinstance(partition, list) and sum(partition) == scaling.get("scaled_layers"):
            options["layers"] = scaling["scaled_layers"]
    graph_mode = compile_config.get("cudagraph_mode") or meta.get("cudagraph_mode")
    graph_modes = {
        "NONE": "none", "FULL_DECODE_ONLY": "decode_only_graph_capture",
        "FULL": "full", "PIECEWISE": "piecewise", "FULL_AND_PIECEWISE": "full_and_piecewise",
    }
    options["graph_capture_mode"] = (
        "none" if argv.get("enforce-eager")
        else (graph_modes[str(graph_mode)] if graph_mode is not None else "decode_only_graph_capture")
    )
    flashcomm = add.get("enable_flashcomm1")
    if flashcomm is None:
        flashcomm = parallel.get("sp") is True
    options.update(enable_flashcomm1=flashcomm, sp=bool(flashcomm) and tp > 1 and ep > 1 and pp == 1)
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
    explicit_hccl = _explicit_hccl_expansion(meta, str(entry.get("hw_sku") or ""))
    if explicit_hccl is not None:
        hccl_mode, hccl_forced, hccl_source = explicit_hccl
        record.update({
            "hccl_op_expansion_mode": hccl_mode,
            "hccl_op_expansion_origin": "env_explicit",
            "hccl_op_expansion_forced_only": hccl_forced,
            "hccl_op_expansion_source": hccl_source,
        })
    role = _json_option(argv, "kv-transfer-config").get("kv_role")
    if role in {"kv_consumer", "kv_producer"}:
        options["role"] = "pd_decode" if role == "kv_consumer" else "pd_prefill"
    for arg in ("block-size", "max-model-len", "max-num-seqs", "max-num-batched-tokens"):
        if arg in argv:
            options[arg.replace("-", "_")] = _integer(argv[arg], arg)
    spec = _json_option(argv, "speculative-config")
    if spec:
        proposals = _integer(spec["num_speculative_tokens"], "num_speculative_tokens")
        use_replay = argv.get("use-replayssm") is True
        options.update(
            spec_method=spec["method"],
            mtp_proposal_tokens=proposals,
            mtp_acceptance_length=min(proposals + 1.0, 1.0 + 0.5 * proposals),
            recover_ssm=use_replay,
        )
        if "enforce_eager" in spec:
            options["draft_enforce_eager"] = spec["enforce_eager"]
    record.update({
        "effective_bs_per_dp": effective,
        "effective_bs_source": source,
        "decode_context": context,
        "is_mtp": bool(spec),
    })
    return options, StepRequest(
        phase="decode", tokens=1, context=context, sequences=effective, scope="model", admission_mode=_PROBE,
    ), quant_group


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


def _silicon_launches(trace: Trace, *, target_only: bool = False) -> tuple[Launch, ...]:
    rows = trace["occurrences"]
    if not rows or trace["status"] != "ok":
        raise ValueError("positive entry requires a nonempty ordered trace")
    if any(index != row["ord"] for index, row in enumerate(rows)):
        raise ValueError("silicon occurrences must have consecutive ordinals in capture order")
    if target_only:
        end = trace["target_row_end"] if "target_row_end" in trace else len(rows)
        rows = rows[:end]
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


def _is_draft_op(op_id: str) -> bool:
    oid = op_id.lower()
    return oid.startswith(_DRAFT_PREFIXES) or ".draft." in oid or "draft_step" in oid


def _target_plan_launches(ev: OriginStepEvaluation, rank: int) -> tuple[Launch, ...]:
    all_launches = plan_launches(ev.physical_plan, ev.evaluated_origin, rank)
    physical = {
        kernel.occurrence_key: kernel
        for plan_rank, kernels in ev.physical_plan.kernels_by_rank
        if plan_rank == rank
        for kernel in kernels
    }
    target_ordinals = {
        ordinal
        for ordinal, row in enumerate(ev.evaluated_origin.kernels)
        if row.occurrence_key in physical and not _is_draft_op(row.occurrence_key[3])
    }
    return tuple(launch for launch in all_launches if launch.parent in target_ordinals)


def _init_timing(entry: Entry, quant_group: str, track_label: str, is_mtp: bool, is_pp: bool) -> Timing:
    receipt = _record(entry.get("receipt_timing"))
    trace = entry["trace"]
    obs_fwd = receipt.get("obs_fwd_ms")
    obs_r0 = receipt.get("obs_fwd_rank0_ms")
    obs_max = receipt.get("obs_fwd_max_rank_ms")
    return {
        "quant_group": quant_group,
        "release_track": track_label,
        "is_mtp": is_mtp,
        "is_pp": is_pp,
        "sim_fwd_ms": None,
        "sim_total_step_ms": None,
        "obs_fwd_ms": float(obs_fwd) if isinstance(obs_fwd, (int, float)) else None,
        "obs_fwd_rank0_ms": float(obs_r0) if isinstance(obs_r0, (int, float)) else None,
        "obs_fwd_max_rank_ms": float(obs_max) if isinstance(obs_max, (int, float)) else None,
        "obs_target_span_ms": round(trace["target_span_us"] / 1000.0, 4) if "target_span_us" in trace else None,
        "obs_step_wall_ms": trace["step_wall_us"] / 1000.0,
        "dev_sum_ms": trace["dev_sum_us"] / 1000.0,
        "target_dev_sum_ms": (
            trace["target_dev_sum_us"] if "target_dev_sum_us" in trace else trace["dev_sum_us"]
        ) / 1000.0,
        "fwd_signed_pct": None,
        "fwd_ape_pct": None,
        "step_signed_pct": None,
        "step_ape_pct": None,
        "target_signed_pct": None,
        "target_ape_pct": None,
    }


def _fill_timing(timing: Timing, ev: OriginStepEvaluation, rank: int, speculative: bool) -> None:
    span = ev.span_ms
    forward: float | None = span
    if speculative:
        target_end: float | None = None
        saw_draft = False
        for kernel in ev.evaluated_origin.kernels:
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
    # For PP>1, full-pipeline span aligns against rank0 / max-rank end-to-end span rather than cross-stage median.
    obs_ref = (
        timing["obs_fwd_rank0_ms"] or timing["obs_fwd_max_rank_ms"] or timing["obs_fwd_ms"]
        if timing["is_pp"]
        else timing["obs_fwd_ms"]
    )
    if obs_ref is not None and obs_ref > 0:
        if forward is not None:
            signed_fwd = (forward - obs_ref) / obs_ref * 100.0
            timing.update({"fwd_signed_pct": signed_fwd, "fwd_ape_pct": abs(signed_fwd)})
        # For MTP, receipt obs_fwd_ms covers target + k*draft, so align sim_total_step_ms.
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
        "pool_entry_id": entry["pool_entry_id"],
        "case_id": entry["case_id"],
        "tier": entry["tier"],
        "status": "ERROR",
        "passed": False,
        "image_track": entry["image_track"],
        "coupling_id": entry["coupling_id"],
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
            options: _OPTIONS = {"layers": 16, "stack_version": pin.value, "admission_mode": _PROBE, **probe}
            request = StepRequest(phase="decode", tokens=1, sequences=1, context=4096,
                                  scope="model", admission_mode=_PROBE)
            model = _MODEL if model is None else model
            sku = "Ascend910_9362" if sku is None else sku
            quant_group = "NGP"
        else:
            if model != _MODEL:
                raise ValueError(f"expected exact model_key {_MODEL}: {model!r}")
            options, request, quant_group = _positive_input(entry, meta, pin, record)
            is_pp = _integer(options["pp"], "pp") > 1
            record["timing"] = _init_timing(entry, quant_group, track_label, bool(record.get("is_mtp")), is_pp)
            trace = entry["trace"]
            silicon = _silicon_launches(trace, target_only=False)
            trace_rank = trace.get("rank")
            rank = 0 if trace_rank is None else trace_rank
            record.update({
                "rank": rank,
                "rank_source": "rank0_convention" if trace_rank is None else "trace",
                "num_silicon_launches": len(silicon),
            })
        if model is None or sku is None:
            raise ValueError("native evaluation requires an exact model and SKU")
        record.update({
            "model_key": model,
            "hw_sku": sku,
            "stack_pin": pin.value,
            "vllm_ascend_git_sha": entry["vllm_ascend_git_sha"],
            "cann_version": cann,
            "options": options,
        })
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
        is_spec = "spec_method" in options
        if "timing" in record:
            _fill_timing(record["timing"], ev, rank, is_spec)
        simulated = plan_launches(ev.physical_plan, ev.evaluated_origin, rank)
        comparison = compare_launches(simulated, silicon)
        structural_v2 = compare_launches_v2(simulated, silicon)
        sim_symbols = tuple(launch.symbol for launch in simulated)
        sil_symbols = tuple(launch.symbol for launch in silicon)
        predicted_counts, observed_counts = Counter(sim_symbols), Counter(sil_symbols)
        symbol_overlap = (predicted_counts & observed_counts).total()
        symbol_lcs = compare_launches(sim_symbols, sil_symbols)["lcs_length"]
        record.update({
            "status": "PASS",
            "comparison": comparison,
            "structural_v2": structural_v2,
            "passed": comparison["passed"],
            "matched_symbols": symbol_overlap,
            "symbol_lcs": symbol_lcs,
            "missing_symbols": dict(observed_counts - predicted_counts),
            "unexpected_symbols": dict(predicted_counts - observed_counts),
        })
        if is_spec:
            sil_target = _silicon_launches(entry["trace"], target_only=True)
            sim_target = _target_plan_launches(ev, rank)
            t_cmp = compare_launches(sim_target, sil_target)
            t_v2 = compare_launches_v2(sim_target, sil_target)
            t_sim_s = tuple(launch.symbol for launch in sim_target)
            t_sil_s = tuple(launch.symbol for launch in sil_target)
            record.update({
                "target_comparison": t_cmp,
                "target_structural_v2": t_v2,
                "target_symbol_lcs": compare_launches(t_sim_s, t_sil_s)["lcs_length"],
                "target_matched_symbols": (Counter(t_sim_s) & Counter(t_sil_s)).total(),
            })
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
    record.update({
        "exception_type": "NativeWorkerFailure",
        "exception": f"{worker.outcome.value} (exit {worker.exit_code})\n{worker.stderr.decode(errors='replace')}",
    })
    return record


def load_oracle(path: Path) -> list[Entry]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    reject_prediction_overrides(payload)
    if payload["schema"] != "glm53-flash-ordered-silicon-oracle/1.0" or payload["source_pool"] != "U133":
        raise ValueError("expected the sealed U133 GLM-5.3-Flash ordered silicon oracle")
    entries = cast(list[Entry], payload["entries"])
    if len(entries) != payload["count"] or Counter(entry["tier"] for entry in entries) != _TIERS:
        raise ValueError("expected 90 TS, 66 STR and 3 NGP entries")
    ids = [entry["pool_entry_id"] for entry in entries]
    if any(not isinstance(identity, str) or not identity.strip() for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("pool_entry_id must be nonempty and unique")
    return entries


def _ape(values: list[float], signed: list[float] | None = None) -> dict[str, int | float | None]:
    return {
        "count": len(values),
        "median_ape_pct": round(statistics.median(values), 3) if values else None,
        "p90_ape_pct": (
            round(statistics.quantiles(values, n=10, method="inclusive")[-1], 3)
            if len(values) > 1 else (round(values[0], 3) if values else None)
        ),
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
        "count": len(compared),
        "exact_ordered_matches": sum(r["comparison"]["exact_ordered_match"] for r in compared),
        "symbol_ordered_lcs_ratio": round(sym_lcs / denom, 5) if denom else None,
        "signature_lcs_ratio": round(sig_lcs / denom, 5) if denom else None,
        "observed_launches": obs,
        "simulated_launches": sim,
        "structural_v2": aggregate_metrics_v2(v2_items) if v2_items else None,
    }


def _counterfactual_summary(records: list[Record]) -> dict[str, object]:
    by_id = {r["pool_entry_id"]: r for r in records if r.get("status") == "PASS" and "timing" in r}
    pairs = (
        (
            "a5_45l_bs4_mso_to_megamoe3",
            "V4B-A5-GLM53FLASH-45L-MXFP8-MSO-MTP3-DP2TP2-RC1__BSPD4_ctx4k",
            "V4B-A5-GLM53FLASH-45L-MXFP8-MAXSTACK-MEGAMOE3-FC1-MTP3-DP2TP2-RC1__BSPD4_ctx4k",
            True,
        ),
        (
            "a5_45l_bs16_mso_to_megamoe3",
            "V4B-A5-GLM53FLASH-45L-MXFP8-MSO-MTP3-DP2TP2-RC1__BSPD16_ctx4k",
            "V4B-A5-GLM53FLASH-45L-MXFP8-MAXSTACK-MEGAMOE3-FC1-MTP3-DP2TP2-RC1__BSPD16_ctx4k",
            True,
        ),
        (
            "a5_16l_bs4_fc1_to_fc1_shdp",
            "V4-A5-GLM53FLASH-16L-W8A8MXFP8-FLASHCOMM1-RC1__ts_clean",
            "V4B-A5-GLM53FLASH-16L-W8A8MXFP8-FLASHCOMM1-SHAREDDP-RC1__ts_clean",
            False,
        ),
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
                "obs_ms": [round(obs_a, 3), round(obs_b, 3)],
                "sim_ms": [round(sim_a, 3), round(sim_b, 3)],
                "obs_delta_pct": round(obs_pct, 2),
                "sim_delta_pct": round(sim_pct, 2),
                "gain_error_pp": round(abs(sim_pct - obs_pct), 2),
                "direction_match": (obs_pct < 0) == (sim_pct < 0),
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
        div = r["comparison"]["first_divergence"]
        if div is not None:
            first[(div["idx"], div["sil_op"], div["sim_op"])] += 1

    parity_by_slice: dict[str, object] = {
        "ALL": _parity_slice(compared),
        "Non-MTP": _parity_slice([r for r in compared if not r.get("is_mtp")]),
        "MTP_full": _parity_slice([r for r in compared if r.get("is_mtp")]),
    }
    for track in _TRACKS:
        parity_by_slice[track] = _parity_slice([r for r in compared if r.get("release_track") == track])
        parity_by_slice[f"{track}_Non-MTP"] = _parity_slice(
            [r for r in compared if r.get("release_track") == track and not r.get("is_mtp")]
        )
    mtp_target_rows = [r for r in compared if "target_comparison" in r]
    if mtp_target_rows:
        t_sym = sum(r["target_symbol_lcs"] for r in mtp_target_rows)
        t_sig = sum(r["target_comparison"]["lcs_length"] for r in mtp_target_rows)
        t_obs = sum(r["target_comparison"]["observed_launches"] for r in mtp_target_rows)
        t_sim = sum(r["target_comparison"]["predicted_launches"] for r in mtp_target_rows)
        t_den = max(t_obs, t_sim)
        t_v2_items = [r["target_structural_v2"] for r in mtp_target_rows if "target_structural_v2" in r]
        parity_by_slice["MTP_target_only"] = {
            "count": len(mtp_target_rows),
            "symbol_ordered_lcs_ratio": round(t_sym / t_den, 5) if t_den else None,
            "signature_lcs_ratio": round(t_sig / t_den, 5) if t_den else None,
            "observed_launches": t_obs,
            "simulated_launches": t_sim,
            "structural_v2": aggregate_metrics_v2(t_v2_items) if t_v2_items else None,
        }

    ts_timing = [r["timing"] for r in positive if r["tier"] == "TS" and "timing" in r and r["status"] == "PASS"]
    ts_buckets: list[tuple[str, list[Timing]]] = [
        ("ALL_TS", ts_timing),
        ("TS_RC1", [t for t in ts_timing if t["release_track"] == "RC1"]),
        ("TS_NIGHTLY", [t for t in ts_timing if t["release_track"] == "NIGHTLY"]),
        ("TS_Non-MTP", [t for t in ts_timing if not t["is_mtp"]]),
        ("TS_MTP", [t for t in ts_timing if t["is_mtp"]]),
        ("TS_PP2", [t for t in ts_timing if t["is_pp"]]),
        *((grp, [t for t in ts_timing if t["quant_group"] == grp]) for grp in _GROUPS),
    ]
    timing_summary: dict[str, object] = {}
    for label, rows in ts_buckets:
        if not rows:
            continue
        timing_summary[label] = {
            "total": len(rows),
            "aligned_step": _ape(
                [t["step_ape_pct"] for t in rows if t["step_ape_pct"] is not None],
                [t["step_signed_pct"] for t in rows if t["step_signed_pct"] is not None],
            ),
            "target_only": _ape(
                [t["target_ape_pct"] for t in rows if t["target_ape_pct"] is not None],
                [t["target_signed_pct"] for t in rows if t["target_signed_pct"] is not None],
            ),
        }

    return {
        "passed": all(r["passed"] for r in records),
        "positive_total": len(positive),
        "PASS": sum(r["status"] == "PASS" for r in positive),
        "ERROR": sum(r["status"] == "ERROR" for r in positive),
        "NGP_total": len(negatives),
        "NGP_rejected": sum(r["status"] in {"NGP_REJECTED", "NGP_WRONG_REJECTION"} for r in negatives),
        "NGP_expected_rejection": sum(r["passed"] for r in negatives),
        "ordered_parity": parity_by_slice,
        "structural_v2": aggregate_metrics_v2([r["structural_v2"] for r in compared if "structural_v2" in r]),
        "top_missing_symbols": missing_symbols.most_common(15),
        "top_unexpected_symbols": unexpected_symbols.most_common(15),
        "top_first_divergences": [
            {"idx": occ[0], "sil_op": occ[1], "sim_op": occ[2], "count": count}
            for occ, count in first.most_common(10)
        ],
        "timing_ts": timing_summary,
        "counterfactuals": _counterfactual_summary(positive),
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
            entries = [
                entry for entry in entries
                if args.case_filter in entry["pool_entry_id"] or args.case_filter in entry["case_id"]
            ]
        entries = entries[:args.limit]
        if not entries:
            raise ValueError("no oracle entries selected")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(_evaluate_isolated, entries))
        summary = summarize(records)
        args.out.parent.mkdir(parents=True, exist_ok=True)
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
