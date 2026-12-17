# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Three explicit L0 persistence codecs without abusing ``sim.canonical_wire/2``.

[Role] Provide clean, auditable, strict read/write codecs for:
  1. ``sim.spec/1``: JSON/YAML user ``SimulationSpec`` preserving ``UNSET`` vs
     ``False`` vs ``0`` tri-state semantics and raising ``SimDiagnosticError``.
  2. ``sim.receipt/1`` & ``sim.comparison/1``: auditable reconstruction of
     ``CompositionReceipt`` and counterfactual ``ModelingComparison``.
  3. ``sim.physical_plan/2``: sealed standalone replay wrapper around
     ``PhysicalKernelPlan`` delegating canonical/realized SHA-256 sealing.
[Invariants] Strictly L0; never imports ``catalog/``, ``resolve/``, ``hub/``,
  ``prediction/``, or ``frontend/``. Rejects unknown keys, retired aliases,
  tampered digests, and unallowlisted classes with ``SimDiagnosticError``.
[Timeouts & Locks] Synchronous bounded JSON/YAML/zlib codec; no locks.
[Side-Effect Policy] File read/write helpers perform disk I/O only when called.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import pickle
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, Protocol, TypeVar

import yaml

from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import JsonObject
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    decode_json_object,
    encode_json,
    normalize_json_object,
    plain_json_object,
)

from .diagnostics import SimDiagnosticError, invalid_value_error, validate_allowed_keys
from .override_codec import (
    SECTION_VALID_KEYS,
    parse_collective_startup_mode,
    parse_feature_track,
    parse_graph_mode,
    parse_hccl_mode,
    parse_matrix_compute_policy,
    parse_moe_comm,
    parse_moe_routing_assumption,
    parse_role,
    parse_spec_method,
    parse_task_queue_level,
)
from .overrides import UNSET, Maybe, is_set
from .profiler_evidence import ProfilerEvidence, decode_profiler_evidence, encode_profiler_evidence
from .receipt import (
    COMPARISON_SCHEMA_VERSION as COMPARISON_SCHEMA_VERSION,
)
from .receipt import (
    RECEIPT_SCHEMA_VERSION as RECEIPT_SCHEMA_VERSION,
)
from .receipt import (
    CompositionReceipt,
)
from .receipt import (
    comparison_from_dict as comparison_from_dict,
)
from .receipt import (
    comparison_to_dict as comparison_to_dict,
)
from .receipt import (
    receipt_from_dict as receipt_from_dict,
)
from .receipt import (
    receipt_to_dict as receipt_to_dict,
)
from .types import (
    AdmissionTier,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from .validation import (
    is_absent,
    narrow_literal,
    opt_bool,
    opt_float,
    opt_float_pairs,
    opt_int,
    opt_int_pairs,
    opt_int_tuple,
    opt_str,
    opt_str_pairs,
    opt_str_set,
    put_pairs_float,
    put_pairs_int,
    put_pairs_str,
    put_scalars,
    req_int,
    req_map,
    req_str,
)

SPEC_SCHEMA_VERSION: Final[Literal["sim.spec/1"]] = "sim.spec/1"
PHYSICAL_PLAN_SCHEMA_VERSION: Final[Literal["sim.physical_plan/2"]] = "sim.physical_plan/2"
_PHYSICAL_PLAN_ENCODING: Final[str] = "zlib+pickle5"
_MAX_DECOMPRESSED_PLAN_BYTES: Final[int] = 256 * 1024 * 1024

CodecFormat = Literal["json", "yaml"]
DecodeFormat = Literal["auto", "json", "yaml"]

_SPEC_TOP_KEYS: Final[frozenset[str]] = frozenset({
    "schema", "model", "hardware", "parallel", "env", "opt",
    "speculation", "workload", "expert", "admission_tier", "profiler_evidence",
})
_PLAN_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset({
    "schema", "plan_schema_version", "physical_plan_sha256", "canonical_sha256",
    "logical_graph_sha256", "stack_id", "canonical_sku", "hardware_env_sha256",
    "kernel_count", "encoding", "payload_sha256", "payload_b64",
})
_ADMISSION_TIER_MAP: Final[dict[str, AdmissionTier]] = {
    "certified_shipping": "certified_shipping",
    "structural_probe": "structural_probe",
    "counterfactual_hypothesis": "counterfactual_hypothesis",
}
_SAFE_UNPICKLE_PREFIXES: Final[tuple[str, ...]] = ("mindie_agent.sim.", "mindie_agent.contracts.")
_SAFE_UNPICKLE_EXACT: Final[frozenset[tuple[str, str]]] = frozenset({
    ("builtins", "frozenset"), ("builtins", "set"), ("builtins", "slice"),
    ("builtins", "bytes"), ("builtins", "bytearray"), ("builtins", "range"),
    ("copyreg", "_reconstructor"), ("collections", "defaultdict"),
    ("collections", "OrderedDict"), ("fractions", "Fraction"),
    ("types", "MappingProxyType"), ("codecs", "encode"),
    ("pathlib", "PosixPath"), ("pathlib", "PurePosixPath"),
    ("enum", "Enum"), ("enum", "StrEnum"), ("enum", "IntEnum"),
})


_V = TypeVar("_V")


class _UnpickledGlobal(Protocol):
    """Typed handle for an allowlisted global object resolved during sealed unpickling."""


def _codec_err(code: str, path: str, value: _V, reason: str, fix: str) -> SimDiagnosticError:
    return SimDiagnosticError(code=code, field_path=path, offending_value=value, reason=reason, suggested_fix=fix)


def _infer_fmt_from_path(path: Path, fmt: DecodeFormat) -> CodecFormat:
    if fmt != "auto":
        return fmt
    return "yaml" if path.suffix.lower() in {".yaml", ".yml"} else "json"


def _parse_mapping(text: str, *, fmt: DecodeFormat, field_path: str) -> JsonObject:
    use_json = fmt == "json" or (fmt == "auto" and text.lstrip().startswith("{"))
    if use_json:
        try:
            return decode_json_object(text)
        except ValueError as exc:
            raise _codec_err("SIM_CODEC_PARSE_ERROR", field_path, text[:80], f"Invalid JSON payload: {exc}", "Provide a valid JSON object.") from exc
    try:
        loaded: JsonTree = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise _codec_err("SIM_CODEC_PARSE_ERROR", field_path, text[:80], f"Invalid YAML payload: {exc}", "Provide a valid YAML mapping.") from exc
    if not isinstance(loaded, dict):
        raise _codec_err("SIM_CODEC_PARSE_ERROR", field_path, type(loaded).__name__, "Top-level YAML document must be a mapping.", "Provide a YAML key-value object.")
    try:
        return normalize_json_object(loaded, path=field_path)
    except (ModelingError, ValueError) as exc:
        raise _codec_err("SIM_CODEC_PARSE_ERROR", field_path, text[:80], f"Invalid YAML payload: {exc}", "Use string keys and JSON-compatible YAML values.") from exc


def _dump_mapping(payload: JsonObject, *, fmt: CodecFormat) -> str:
    plain = plain_json_object(payload)
    if fmt == "json":
        return json.dumps(plain, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    rendered: str = yaml.safe_dump(plain, sort_keys=True, allow_unicode=True, default_flow_style=False)
    return rendered


def _require_schema(raw: Mapping[str, _V], expected: str, *, allow_omitted: bool = False) -> None:
    if "schema" not in raw:
        if allow_omitted:
            return
        raise _codec_err("SIM_CODEC_SCHEMA_MISSING", "schema", None, f"Missing required schema tag; expected {expected!r}.", f"Set 'schema': {expected!r}.")
    if raw["schema"] != expected:
        raise _codec_err("SIM_CODEC_SCHEMA_MISMATCH", "schema", raw["schema"], f"Expected schema {expected!r}, got {raw['schema']!r}.", f"Use codec for {raw['schema']!r} or upgrade to {expected!r}.")


# ---------------------------------------------------------------------------
# Codec 1: sim.spec/1 — User SimulationSpec (JSON / YAML, tri-state safe)
# ---------------------------------------------------------------------------

def spec_to_dict(spec: SimulationSpec) -> JsonObject:
    """Serialize ``SimulationSpec`` to clean ``sim.spec/1`` mapping (omitting ``UNSET``)."""
    hw: JsonObject = {"num_devices": spec.hardware.num_devices, "sku": spec.hardware.sku}
    put_scalars(hw, (("ranks_per_node", spec.hardware.ranks_per_node), ("topology_preset", spec.hardware.topology_preset), ("superpod_size", spec.hardware.superpod_size)))

    p = spec.parallel
    par: JsonObject = {}
    put_scalars(par, (
        ("tp", p.tp), ("dp", p.dp), ("ep", p.ep), ("pp", p.pp), ("pcp", p.pcp), ("dcp", p.dcp),
        ("sp", p.sp), ("shared_expert_dp", p.shared_expert_dp),
        ("redundant_experts_per_rank", p.redundant_experts_per_rank),
        ("pcp_o_proj_weight_sharding", p.pcp_o_proj_weight_sharding), ("dcp_q_replicate", p.dcp_q_replicate),
    ))
    if is_set(p.pp_layer_partition):
        par["pp_layer_partition"] = list(p.pp_layer_partition)
    put_pairs_int(par, "scoped_tp", p.scoped_tp)
    put_pairs_int(par, "linear_sharding", p.linear_sharding)

    e = spec.env
    env: JsonObject = {}
    put_scalars(env, (
        ("stack", e.stack), ("stack_pin", e.stack_pin), ("cann_version", e.cann_version),
        ("hccl_op_expansion_mode", e.hccl_op_expansion_mode),
        ("hccl_buffsize_mib", e.hccl_buffsize_mib), ("hccl_buffsize_ep_mib", e.hccl_buffsize_ep_mib),
        ("hccl_intra_roce_enable", e.hccl_intra_roce_enable),
        ("hccl_intra_pcie_enable", e.hccl_intra_pcie_enable), ("task_queue_level", e.task_queue_level),
    ))
    put_pairs_str(env, "hccl_algorithms", e.hccl_algorithms)
    put_pairs_str(env, "allocator_settings", e.allocator_settings)
    if is_set(e.installed_providers):
        env["installed_providers"] = list(sorted(e.installed_providers))
    put_pairs_str(env, "provider_evidence", e.provider_evidence)

    o = spec.opt
    opt: JsonObject = {}
    put_scalars(opt, (
        ("quant", o.quant), ("kv_cache_dtype", o.kv_cache_dtype), ("indexer_kv_dtype", o.indexer_kv_dtype),
        ("graph_capture", o.graph_capture), ("torch_compile", o.torch_compile), ("npugraph_ex", o.npugraph_ex),
        ("flashcomm1", o.flashcomm1), ("fused_mc2", o.fused_mc2), ("prefill_mc2", o.prefill_mc2),
        ("force_eplb", o.force_eplb), ("mlapo", o.mlapo),
        ("multistream_shared_expert", o.multistream_shared_expert),
        ("sfa_dcp_sharded_indexer", o.sfa_dcp_sharded_indexer), ("moe_comm_mode", o.moe_comm_mode),
        ("engram_cpu_offload", o.engram_cpu_offload), ("sparse_kv_offload", o.sparse_kv_offload),
        ("feature_track", o.feature_track),
    ))

    s = spec.speculation
    sp_doc: JsonObject = {}
    put_scalars(sp_doc, (
        ("method", s.method), ("draft_model", s.draft_model), ("proposal_tokens", s.proposal_tokens),
        ("acceptance_length", s.acceptance_length), ("observed_acceptance_length", s.observed_acceptance_length),
        ("draft_max_model_len", s.draft_max_model_len), ("draft_enforce_eager", s.draft_enforce_eager),
        ("recover_ssm", s.recover_ssm), ("allow_synthetic_gqa_draft", s.allow_synthetic_gqa_draft),
    ))

    w = spec.workload
    wl: JsonObject = {}
    put_scalars(wl, (
        ("prompt_tokens", w.prompt_tokens), ("output_tokens", w.output_tokens),
        ("concurrency", w.concurrency), ("prefix_tokens", w.prefix_tokens),
        ("arrival_gap_ms", w.arrival_gap_ms), ("block_size", w.block_size),
        ("max_model_len", w.max_model_len), ("max_num_seqs", w.max_num_seqs),
        ("max_num_batched_tokens", w.max_num_batched_tokens), ("chunked_prefill", w.chunked_prefill),
        ("async_scheduling", w.async_scheduling), ("role", w.role),
        ("ttft_slo_ms", w.ttft_slo_ms), ("tpot_slo_ms", w.tpot_slo_ms),
        ("pd_kv_transfer", w.pd_kv_transfer), ("prefix_cache", w.prefix_cache),
        ("recompute_scheduler_enable", w.recompute_scheduler_enable),
        ("moe_routing_assumption", w.moe_routing_assumption),
        ("moe_routing_phase", w.moe_routing_phase),
    ))

    x = spec.expert
    exp: JsonObject = {}
    put_scalars(exp, (
        ("layers", x.layers), ("n_routed_experts", x.n_routed_experts),
        ("num_experts_per_tok", x.num_experts_per_tok), ("promote_dense_to_moe", x.promote_dense_to_moe),
        ("language_model_only", x.language_model_only), ("collective_startup_mode", x.collective_startup_mode),
        ("matrix_compute_policy", x.matrix_compute_policy),
    ))
    put_pairs_str(exp, "hardware_derivation", x.hardware_derivation)
    put_pairs_float(exp, "fabric_overrides", x.fabric_overrides)
    put_pairs_str(exp, "diffusion_options", x.diffusion_options)

    out: JsonObject = {"admission_tier": spec.admission_tier, "hardware": hw, "model": spec.model, "schema": SPEC_SCHEMA_VERSION}
    for sec_name, sec_doc in (("parallel", par), ("env", env), ("opt", opt), ("speculation", sp_doc), ("workload", wl), ("expert", exp)):
        if sec_doc:
            out[sec_name] = sec_doc
    if is_set(spec.profiler_evidence):
        out["profiler_evidence"] = encode_profiler_evidence(spec.profiler_evidence)
    return out


def _section_map(data: Mapping[str, _V], section: str) -> JsonObject:
    raw: JsonObject = {} if is_absent(data, section) else req_map(data, section, section)
    allowed = (
        SECTION_VALID_KEYS[section] | frozenset({"recompute_scheduler_enable"})
        if section == "workload"
        else SECTION_VALID_KEYS[section]
    )
    validate_allowed_keys(raw, allowed, section=section)
    return raw


def spec_from_dict(data: Mapping[str, _V]) -> SimulationSpec:
    """Reconstruct ``SimulationSpec`` from ``sim.spec/1`` mapping preserving tri-state ``UNSET``."""
    _require_schema(data, SPEC_SCHEMA_VERSION, allow_omitted=True)
    validate_allowed_keys(data, _SPEC_TOP_KEYS)
    model = req_str(data, "model", "model")
    hw_raw = req_map(data, "hardware", "hardware")
    validate_allowed_keys(hw_raw, SECTION_VALID_KEYS["hardware"], section="hardware")
    hardware = HardwareTarget(
        sku=req_str(hw_raw, "sku", "hardware.sku"),
        num_devices=req_int(hw_raw, "num_devices", "hardware.num_devices") if "num_devices" in hw_raw else 1,
        ranks_per_node=opt_int(hw_raw, "ranks_per_node", "hardware.ranks_per_node"),
        topology_preset=opt_str(hw_raw, "topology_preset", "hardware.topology_preset"),
        superpod_size=opt_int(hw_raw, "superpod_size", "hardware.superpod_size"),
    )
    p = _section_map(data, "parallel")
    parallel = ParallelSpec(
        tp=opt_int(p, "tp", "parallel.tp"), dp=opt_int(p, "dp", "parallel.dp"),
        ep=opt_int(p, "ep", "parallel.ep"), pp=opt_int(p, "pp", "parallel.pp"),
        pcp=opt_int(p, "pcp", "parallel.pcp"), dcp=opt_int(p, "dcp", "parallel.dcp"),
        sp=opt_bool(p, "sp", "parallel.sp"),
        pp_layer_partition=opt_int_tuple(p, "pp_layer_partition", "parallel.pp_layer_partition"),
        scoped_tp=opt_int_pairs(p, "scoped_tp", "parallel.scoped_tp"),
        shared_expert_dp=opt_bool(p, "shared_expert_dp", "parallel.shared_expert_dp"),
        redundant_experts_per_rank=opt_int(p, "redundant_experts_per_rank", "parallel.redundant_experts_per_rank"),
        linear_sharding=opt_int_pairs(p, "linear_sharding", "parallel.linear_sharding"),
        pcp_o_proj_weight_sharding=opt_bool(p, "pcp_o_proj_weight_sharding", "parallel.pcp_o_proj_weight_sharding"),
        dcp_q_replicate=opt_bool(p, "dcp_q_replicate", "parallel.dcp_q_replicate"),
    )
    e = _section_map(data, "env")
    env = RuntimeEnv(
        stack=opt_str(e, "stack", "env.stack"), stack_pin=opt_str(e, "stack_pin", "env.stack_pin"),
        cann_version=opt_str(e, "cann_version", "env.cann_version"),
        hccl_op_expansion_mode=UNSET if is_absent(e, "hccl_op_expansion_mode") else parse_hccl_mode(req_str(e, "hccl_op_expansion_mode", "env.hccl_op_expansion_mode"), "env.hccl_op_expansion_mode"),
        hccl_algorithms=opt_str_pairs(e, "hccl_algorithms", "env.hccl_algorithms"),
        hccl_buffsize_mib=opt_int(e, "hccl_buffsize_mib", "env.hccl_buffsize_mib"),
        hccl_buffsize_ep_mib=opt_int(e, "hccl_buffsize_ep_mib", "env.hccl_buffsize_ep_mib"),
        hccl_intra_roce_enable=opt_bool(e, "hccl_intra_roce_enable", "env.hccl_intra_roce_enable"),
        hccl_intra_pcie_enable=opt_bool(e, "hccl_intra_pcie_enable", "env.hccl_intra_pcie_enable"),
        task_queue_level=UNSET if is_absent(e, "task_queue_level") else parse_task_queue_level(req_int(e, "task_queue_level", "env.task_queue_level"), "env.task_queue_level"),
        allocator_settings=opt_str_pairs(e, "allocator_settings", "env.allocator_settings"),
        installed_providers=opt_str_set(e, "installed_providers", "env.installed_providers"),
        provider_evidence=opt_str_pairs(e, "provider_evidence", "env.provider_evidence"),
    )
    o = _section_map(data, "opt")
    opt = OptimizationSpec(
        quant=opt_str(o, "quant", "opt.quant"), kv_cache_dtype=opt_str(o, "kv_cache_dtype", "opt.kv_cache_dtype"),
        indexer_kv_dtype=opt_str(o, "indexer_kv_dtype", "opt.indexer_kv_dtype"),
        graph_capture=UNSET if is_absent(o, "graph_capture") else parse_graph_mode(req_str(o, "graph_capture", "opt.graph_capture"), "opt.graph_capture"),
        torch_compile=opt_bool(o, "torch_compile", "opt.torch_compile"),
        npugraph_ex=opt_bool(o, "npugraph_ex", "opt.npugraph_ex"),
        flashcomm1=opt_bool(o, "flashcomm1", "opt.flashcomm1"), fused_mc2=opt_int(o, "fused_mc2", "opt.fused_mc2"),
        prefill_mc2=opt_bool(o, "prefill_mc2", "opt.prefill_mc2"), force_eplb=opt_bool(o, "force_eplb", "opt.force_eplb"),
        mlapo=opt_bool(o, "mlapo", "opt.mlapo"),
        multistream_shared_expert=opt_bool(o, "multistream_shared_expert", "opt.multistream_shared_expert"),
        sfa_dcp_sharded_indexer=opt_bool(o, "sfa_dcp_sharded_indexer", "opt.sfa_dcp_sharded_indexer"),
        moe_comm_mode=UNSET if is_absent(o, "moe_comm_mode") else parse_moe_comm(req_str(o, "moe_comm_mode", "opt.moe_comm_mode"), "opt.moe_comm_mode"),
        engram_cpu_offload=opt_bool(o, "engram_cpu_offload", "opt.engram_cpu_offload"),
        sparse_kv_offload=opt_bool(o, "sparse_kv_offload", "opt.sparse_kv_offload"),
        feature_track=UNSET if is_absent(o, "feature_track") else parse_feature_track(req_str(o, "feature_track", "opt.feature_track"), "opt.feature_track"),
    )
    s = _section_map(data, "speculation")
    speculation = SpeculationSpec(
        method=UNSET if is_absent(s, "method") else parse_spec_method(req_str(s, "method", "speculation.method"), "speculation.method"),
        draft_model=opt_str(s, "draft_model", "speculation.draft_model"),
        proposal_tokens=opt_int(s, "proposal_tokens", "speculation.proposal_tokens"),
        acceptance_length=opt_float(s, "acceptance_length", "speculation.acceptance_length"),
        observed_acceptance_length=opt_float(s, "observed_acceptance_length", "speculation.observed_acceptance_length"),
        draft_max_model_len=opt_int(s, "draft_max_model_len", "speculation.draft_max_model_len"),
        draft_enforce_eager=opt_bool(s, "draft_enforce_eager", "speculation.draft_enforce_eager"),
        recover_ssm=opt_bool(s, "recover_ssm", "speculation.recover_ssm"),
        allow_synthetic_gqa_draft=opt_bool(s, "allow_synthetic_gqa_draft", "speculation.allow_synthetic_gqa_draft"),
    )
    w = _section_map(data, "workload")
    workload = WorkloadSpec(
        prompt_tokens=opt_int(w, "prompt_tokens", "workload.prompt_tokens"),
        output_tokens=opt_int(w, "output_tokens", "workload.output_tokens"),
        concurrency=opt_int(w, "concurrency", "workload.concurrency"),
        prefix_tokens=opt_int(w, "prefix_tokens", "workload.prefix_tokens"),
        arrival_gap_ms=opt_float(w, "arrival_gap_ms", "workload.arrival_gap_ms"),
        block_size=opt_int(w, "block_size", "workload.block_size"),
        max_model_len=opt_int(w, "max_model_len", "workload.max_model_len"),
        max_num_seqs=opt_int(w, "max_num_seqs", "workload.max_num_seqs"),
        max_num_batched_tokens=opt_int(w, "max_num_batched_tokens", "workload.max_num_batched_tokens"),
        chunked_prefill=opt_bool(w, "chunked_prefill", "workload.chunked_prefill"),
        async_scheduling=opt_bool(w, "async_scheduling", "workload.async_scheduling"),
        role=UNSET if is_absent(w, "role") else parse_role(req_str(w, "role", "workload.role"), "workload.role"),
        ttft_slo_ms=opt_float(w, "ttft_slo_ms", "workload.ttft_slo_ms"),
        tpot_slo_ms=opt_float(w, "tpot_slo_ms", "workload.tpot_slo_ms"),
        pd_kv_transfer=opt_str(w, "pd_kv_transfer", "workload.pd_kv_transfer"),
        prefix_cache=opt_bool(w, "prefix_cache", "workload.prefix_cache"),
        recompute_scheduler_enable=opt_bool(w, "recompute_scheduler_enable", "workload.recompute_scheduler_enable"),
        moe_routing_assumption=(
            UNSET
            if is_absent(w, "moe_routing_assumption")
            else parse_moe_routing_assumption(
                req_str(w, "moe_routing_assumption", "workload.moe_routing_assumption"),
                "workload.moe_routing_assumption",
            )
        ),
        moe_routing_phase=opt_int(w, "moe_routing_phase", "workload.moe_routing_phase"),
    )
    x = _section_map(data, "expert")
    expert = ExpertOverrides(
        layers=opt_int(x, "layers", "expert.layers"),
        n_routed_experts=opt_int(x, "n_routed_experts", "expert.n_routed_experts"),
        num_experts_per_tok=opt_int(x, "num_experts_per_tok", "expert.num_experts_per_tok"),
        promote_dense_to_moe=opt_bool(x, "promote_dense_to_moe", "expert.promote_dense_to_moe"),
        language_model_only=opt_bool(x, "language_model_only", "expert.language_model_only"),
        collective_startup_mode=UNSET if is_absent(x, "collective_startup_mode") else parse_collective_startup_mode(req_str(x, "collective_startup_mode", "expert.collective_startup_mode"), "expert.collective_startup_mode"),
        matrix_compute_policy=UNSET if is_absent(x, "matrix_compute_policy") else parse_matrix_compute_policy(req_str(x, "matrix_compute_policy", "expert.matrix_compute_policy"), "expert.matrix_compute_policy"),
        hardware_derivation=opt_str_pairs(x, "hardware_derivation", "expert.hardware_derivation"),
        fabric_overrides=opt_float_pairs(x, "fabric_overrides", "expert.fabric_overrides"),
        diffusion_options=opt_str_pairs(x, "diffusion_options", "expert.diffusion_options"),
    )
    tier: AdmissionTier = "certified_shipping" if is_absent(data, "admission_tier") else narrow_literal(data, "admission_tier", _ADMISSION_TIER_MAP, "admission_tier")
    evidence: Maybe[ProfilerEvidence] = UNSET if is_absent(data, "profiler_evidence") else decode_profiler_evidence(req_map(data, "profiler_evidence", "profiler_evidence"))
    return SimulationSpec(
        model=model, hardware=hardware, parallel=parallel, env=env, opt=opt,
        speculation=speculation, workload=workload, expert=expert,
        admission_tier=tier, profiler_evidence=evidence,
    )


def encode_spec(spec: SimulationSpec, *, fmt: CodecFormat = "json") -> str:
    """Encode ``SimulationSpec`` as ``sim.spec/1`` JSON or YAML text."""
    return _dump_mapping(spec_to_dict(spec), fmt=fmt)


def decode_spec(text: str, *, fmt: DecodeFormat = "auto") -> SimulationSpec:
    """Decode ``sim.spec/1`` JSON or YAML text into a frozen ``SimulationSpec``."""
    return spec_from_dict(_parse_mapping(text, fmt=fmt, field_path="spec"))


def write_spec(spec: SimulationSpec, path: Path | str, *, fmt: DecodeFormat = "auto") -> Path:
    """Write ``SimulationSpec`` to disk in ``sim.spec/1`` JSON or YAML format."""
    target = Path(path)
    target.write_text(encode_spec(spec, fmt=_infer_fmt_from_path(target, fmt)), encoding="utf-8")
    return target


def read_spec(path: Path | str, *, fmt: DecodeFormat = "auto") -> SimulationSpec:
    """Read and validate a ``sim.spec/1`` JSON or YAML file from disk."""
    source = Path(path)
    return decode_spec(source.read_text(encoding="utf-8"), fmt=_infer_fmt_from_path(source, fmt))


# ---------------------------------------------------------------------------
# Codec 2: sim.receipt/1 & sim.comparison/1 — Auditable receipts & comparisons
# ---------------------------------------------------------------------------

def encode_receipt(receipt: CompositionReceipt, *, fmt: CodecFormat = "json") -> str:
    """Encode ``CompositionReceipt`` as ``sim.receipt/1`` JSON or YAML text."""
    return _dump_mapping(receipt_to_dict(receipt), fmt=fmt)


def decode_receipt(text: str, *, fmt: DecodeFormat = "auto") -> CompositionReceipt:
    """Decode ``sim.receipt/1`` JSON or YAML text into a frozen ``CompositionReceipt``."""
    return receipt_from_dict(_parse_mapping(text, fmt=fmt, field_path="receipt"))


def write_receipt(receipt: CompositionReceipt, path: Path | str, *, fmt: DecodeFormat = "auto") -> Path:
    """Write ``CompositionReceipt`` to disk in ``sim.receipt/1`` format."""
    target = Path(path)
    target.write_text(encode_receipt(receipt, fmt=_infer_fmt_from_path(target, fmt)), encoding="utf-8")
    return target


def read_receipt(path: Path | str, *, fmt: DecodeFormat = "auto") -> CompositionReceipt:
    """Read and validate a ``sim.receipt/1`` file from disk."""
    source = Path(path)
    return decode_receipt(source.read_text(encoding="utf-8"), fmt=_infer_fmt_from_path(source, fmt))


def encode_comparison(comparison: ModelingComparison, *, fmt: CodecFormat = "json") -> str:
    """Encode ``ModelingComparison`` as ``sim.comparison/1`` JSON or YAML text."""
    return _dump_mapping(comparison_to_dict(comparison), fmt=fmt)


def decode_comparison(text: str, *, fmt: DecodeFormat = "auto") -> ModelingComparison:
    """Decode ``sim.comparison/1`` JSON or YAML text into a frozen ``ModelingComparison``."""
    return comparison_from_dict(_parse_mapping(text, fmt=fmt, field_path="comparison"))


def write_comparison(comparison: ModelingComparison, path: Path | str, *, fmt: DecodeFormat = "auto") -> Path:
    """Write ``ModelingComparison`` to disk in ``sim.comparison/1`` format."""
    target = Path(path)
    target.write_text(encode_comparison(comparison, fmt=_infer_fmt_from_path(target, fmt)), encoding="utf-8")
    return target


def read_comparison(path: Path | str, *, fmt: DecodeFormat = "auto") -> ModelingComparison:
    """Read and validate a ``sim.comparison/1`` file from disk."""
    source = Path(path)
    return decode_comparison(source.read_text(encoding="utf-8"), fmt=_infer_fmt_from_path(source, fmt))


# ---------------------------------------------------------------------------
# Codec 3: sim.physical_plan/2 — Sealed PhysicalKernelPlan replay wrapper
# ---------------------------------------------------------------------------

class _SealedPlanUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only MindIE-Sim IR/contract types and immutable stdlib atoms."""

    def find_class(self, module: str, name: str) -> _UnpickledGlobal:
        allowed = (module, name) in _SAFE_UNPICKLE_EXACT or module.startswith(_SAFE_UNPICKLE_PREFIXES)
        if not allowed:
            raise _codec_err("SIM_CODEC_UNSAFE_PAYLOAD", "physical_plan.payload", f"{module}.{name}", f"Disallowed class {module}.{name!r}.", "Re-seal with encode_physical_plan().")
        for part in name.split("."):
            if not part or (part.startswith("__") and part.endswith("__")):
                raise _codec_err("SIM_CODEC_UNSAFE_PAYLOAD", "physical_plan.payload", f"{module}.{name}", f"Disallowed attribute traversal in {module}.{name!r}.", "Re-seal with encode_physical_plan().")
        resolved: _UnpickledGlobal = super().find_class(module, name)
        return resolved


def _parse_plan_envelope(raw: bytes | str) -> JsonObject:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    env = _parse_mapping(text, fmt="json", field_path="physical_plan")
    _require_schema(env, PHYSICAL_PLAN_SCHEMA_VERSION)
    validate_allowed_keys(env, _PLAN_ENVELOPE_KEYS)
    return env


def inspect_physical_plan_header(raw: bytes | str) -> JsonObject:
    """Read ``sim.physical_plan/2`` metadata and SHA-256 digests without decoding the plan body."""
    env = _parse_plan_envelope(raw)
    return {
        "canonical_sha256": req_str(env, "canonical_sha256", "physical_plan.canonical_sha256"),
        "canonical_sku": req_str(env, "canonical_sku", "physical_plan.canonical_sku"),
        "encoding": req_str(env, "encoding", "physical_plan.encoding"),
        "hardware_env_sha256": req_str(env, "hardware_env_sha256", "physical_plan.hardware_env_sha256"),
        "kernel_count": req_int(env, "kernel_count", "physical_plan.kernel_count"),
        "logical_graph_sha256": req_str(env, "logical_graph_sha256", "physical_plan.logical_graph_sha256"),
        "payload_sha256": req_str(env, "payload_sha256", "physical_plan.payload_sha256"),
        "physical_plan_sha256": req_str(env, "physical_plan_sha256", "physical_plan.physical_plan_sha256"),
        "plan_schema_version": req_str(env, "plan_schema_version", "physical_plan.plan_schema_version"),
        "schema": PHYSICAL_PLAN_SCHEMA_VERSION,
        "stack_id": req_str(env, "stack_id", "physical_plan.stack_id"),
    }


def encode_physical_plan(plan: PhysicalKernelPlan) -> bytes:
    """Seal ``PhysicalKernelPlan`` into standalone ``sim.physical_plan/2`` UTF-8 JSON bytes."""
    if not isinstance(plan, PhysicalKernelPlan):
        raise invalid_value_error("physical_plan", type(plan).__name__, reason="Expected PhysicalKernelPlan.", suggested_fix="Pass a compiled PhysicalKernelPlan.")
    compressed = zlib.compress(pickle.dumps(plan, protocol=5), level=6)
    envelope: JsonObject = {
        "canonical_sha256": canonical_sha256(plan), "canonical_sku": plan.hardware_env.canonical_sku,
        "encoding": _PHYSICAL_PLAN_ENCODING, "hardware_env_sha256": plan.hardware_env.env_sha256,
        "kernel_count": sum(len(ks) for _, ks in plan.kernels_by_rank),
        "logical_graph_sha256": plan.logical_graph_sha256,
        "payload_b64": base64.b64encode(compressed).decode("ascii"),
        "payload_sha256": hashlib.sha256(compressed).hexdigest(),
        "physical_plan_sha256": plan.physical_plan_sha256,
        "plan_schema_version": plan.schema_version,
        "schema": PHYSICAL_PLAN_SCHEMA_VERSION, "stack_id": plan.stack_id,
    }
    return encode_json(envelope, sort_keys=True, compact=True, ensure_ascii=True).encode("ascii")


def decode_physical_plan(raw: bytes | str, *, validate_abis: bool = True) -> PhysicalKernelPlan:
    """Decode and verify a sealed ``sim.physical_plan/2`` artifact for standalone replay."""
    env = _parse_plan_envelope(raw)
    encoding = req_str(env, "encoding", "physical_plan.encoding")
    if encoding != _PHYSICAL_PLAN_ENCODING:
        raise _codec_err("SIM_CODEC_UNSUPPORTED_ENCODING", "physical_plan.encoding", encoding, f"Unsupported encoding {encoding!r}.", f"Use {_PHYSICAL_PLAN_ENCODING!r}.")
    payload_b64 = req_str(env, "payload_b64", "physical_plan.payload_b64")
    exp_payload_sha = req_str(env, "payload_sha256", "physical_plan.payload_sha256")
    exp_plan_sha = req_str(env, "physical_plan_sha256", "physical_plan.physical_plan_sha256")
    exp_canon_sha = req_str(env, "canonical_sha256", "physical_plan.canonical_sha256")
    try:
        compressed = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise _codec_err("SIM_CODEC_PARSE_ERROR", "physical_plan.payload_b64", payload_b64[:32], f"Corrupt base64: {exc}", "Verify artifact integrity.") from exc
    if hashlib.sha256(compressed).hexdigest() != exp_payload_sha:
        raise _codec_err("SIM_CODEC_DIGEST_MISMATCH", "physical_plan.payload_sha256", exp_payload_sha, "Compressed payload SHA-256 mismatch.", "Re-export sealed physical plan.")
    try:
        decomp = zlib.decompressobj()
        raw_bytes = decomp.decompress(compressed, _MAX_DECOMPRESSED_PLAN_BYTES + 1)
    except zlib.error as exc:
        raise _codec_err("SIM_CODEC_PARSE_ERROR", "physical_plan.payload_b64", exp_payload_sha, f"Decompression failed: {exc}", "Re-export physical plan.") from exc
    if len(raw_bytes) > _MAX_DECOMPRESSED_PLAN_BYTES or decomp.unconsumed_tail:
        raise _codec_err("SIM_CODEC_PAYLOAD_TOO_LARGE", "physical_plan.payload_b64", len(raw_bytes), f"Exceeds {_MAX_DECOMPRESSED_PLAN_BYTES} B cap.", "Verify artifact size.")
    try:
        loaded: PhysicalKernelPlan | _UnpickledGlobal = _SealedPlanUnpickler(io.BytesIO(raw_bytes)).load()
    except (pickle.UnpicklingError, EOFError, ImportError, ValueError, TypeError) as exc:
        if isinstance(exc, SimDiagnosticError):
            raise
        raise _codec_err("SIM_CODEC_PARSE_ERROR", "physical_plan.payload", str(exc), f"Failed to decode payload: {exc}", "Re-seal PhysicalKernelPlan.") from exc
    if not isinstance(loaded, PhysicalKernelPlan):
        raise _codec_err("SIM_CODEC_TYPE_MISMATCH", "physical_plan", type(loaded).__name__, "Payload is not PhysicalKernelPlan.", "Pass a sim.physical_plan/2 artifact.")
    if loaded.physical_plan_sha256 != exp_plan_sha:
        raise _codec_err("SIM_CODEC_DIGEST_MISMATCH", "physical_plan.physical_plan_sha256", loaded.physical_plan_sha256, "Realized plan SHA mismatch.", "Re-seal physical plan.")
    if canonical_sha256(loaded) != exp_canon_sha:
        raise _codec_err("SIM_CODEC_DIGEST_MISMATCH", "physical_plan.canonical_sha256", exp_canon_sha, "Canonical plan SHA mismatch.", "Re-seal physical plan.")
    if validate_abis:
        try:
            loaded.validate_executable_abis()
        except ModelingError as exc:
            raise _codec_err("SIM_CODEC_INVARIANT_VIOLATION", "physical_plan", str(exc), f"Executable ABI validation failed: {exc}", "Re-compile via admission spine.") from exc
    return loaded


def write_physical_plan(plan: PhysicalKernelPlan, path: Path | str) -> Path:
    """Write a sealed ``sim.physical_plan/2`` binary artifact to disk."""
    target = Path(path)
    target.write_bytes(encode_physical_plan(plan))
    return target


def read_physical_plan(path: Path | str, *, validate_abis: bool = True) -> PhysicalKernelPlan:
    """Read and verify a sealed ``sim.physical_plan/2`` artifact from disk."""
    return decode_physical_plan(Path(path).read_bytes(), validate_abis=validate_abis)


__all__ = [
    "COMPARISON_SCHEMA_VERSION",
    "PHYSICAL_PLAN_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "SPEC_SCHEMA_VERSION",
    "CodecFormat",
    "DecodeFormat",
    "comparison_from_dict",
    "comparison_to_dict",
    "decode_comparison",
    "decode_physical_plan",
    "decode_receipt",
    "decode_spec",
    "encode_comparison",
    "encode_physical_plan",
    "encode_receipt",
    "encode_spec",
    "inspect_physical_plan_header",
    "read_comparison",
    "read_physical_plan",
    "read_receipt",
    "read_spec",
    "receipt_from_dict",
    "receipt_to_dict",
    "spec_from_dict",
    "spec_to_dict",
    "write_comparison",
    "write_physical_plan",
    "write_receipt",
    "write_spec",
]
