# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower onboarding plans for bounded profiler runs and verify captures before sealing."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from mindie_agent.contracts.ir import CaptureMode, TimingMode
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.backends.ascend import ResolvedSkuProfile as ResolvedSkuProfile
from mindie_agent.sim.export import matrix_projection
from mindie_agent.sim.ir.abi_derivation import derive_modeled_abi_invocation
from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.observations import acquisition
from mindie_agent.sim.observations.acquisition import collect_rank_outputs as _collect_rank_outputs
from mindie_agent.sim.reconciliation.campaign_integrity import observation_duration_us
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.json_wire import normalize_json_object
from mindie_agent.sim.schema.parallel import ParallelSpec

from . import contracts, whitebox_runner
from .contracts import _as_int, _copy_document, _optional_wire_int, _require, _wire_items
from .scoped_profiles import temporary_scaffold_profile

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.types import Phase
    from mindie_agent.sim.schema.bench_matrix import BenchJson
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec

# Onboarding uses Python wire documents, including tuple-backed sequences and
# explicit None values that must survive capture sealing unchanged.
_ProfilerJson: typing.TypeAlias = contracts._DocumentValue
_Document: typing.TypeAlias = contracts._Document
_DocumentDict: typing.TypeAlias = contracts._DocumentDict

class _LoweredOp(typing.TypedDict):
    op_id: str
    family: str
    recipe: str
    abi_invocation: _Document
    dtype: str
    quant_mode: str
    local_shape: tuple[int, ...]
    deps: tuple[str, ...]
    link_bytes: int
    matrix_groups: int
    matrix_group_rows: tuple[int, ...]
    group_axis: str
    query_layout: str
    cache_layout: str
    output_layout: str
    kv_len: int
    page_count: int
    partial_count: int

class _PointBinding(typing.TypedDict):
    level: str
    phase: str
    target_family: str
    target_op_id: str
    target_op_ids: list[str]
    measured_binding: _DocumentDict
    sim_case: _DocumentDict
    expected_shape: _DocumentDict
    profiler_family: str
    profiler_recipe: str
    profiler_builder: str
    implementation: str
def _require_document(value: _ProfilerJson) -> _Document:
    if not isinstance(value, Mapping):
        raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")
    return value
def _model_ref(value: _ProfilerJson | os.PathLike[str] | ModelSpec) -> str | Path | _Document | ModelSpec:
    from mindie_agent.sim.schema.model import ModelSpec

    if isinstance(value, (str, Mapping, ModelSpec)):
        return value
    if isinstance(value, os.PathLike):
        return Path(value)
    raise TypeError(f"expected str, bytes or os.PathLike object, not {type(value).__name__}")
def _first_layer(value: _ProfilerJson) -> _ProfilerJson:
    if isinstance(value, Sequence):
        return value[0]
    if isinstance(value, Mapping):
        raise KeyError(0)
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")
_DEFAULT_ATTENTION_HEADS, _INDEXER_ATTENTION_HEADS = 16, 32
_MLA_LATENT_DIM, _MLA_ROPE_DIM, _MLA_HEAD_DIM, _MLA_BLOCK_SIZE = 512, 64, 128, 128
_MLA_HIDDEN_WIDTH, _MLA_BF16_BYTES, _MLA_DENSE_INTERMEDIATE, _MLA_MOE_INTERMEDIATE = 2048, 2, 10944, 1408
_MLA_SHARED_EXPERTS, _MLA_PROBE_LAYERS, _MLA_PROBE_VOCAB = 2, 2, 102400
_MLA_INDEX_Q_LORA_RANK, _MLA_INDEX_DEFAULT_TOPK, _MLA_FIRST_K_DENSE_REPLACE = 1536, 2048, 1
_MOE_TOPK_EXPERTS, _MOE_EXPERT_BANK, _MOE_GATE_UP_WIDTH = 6, 64, 2816
_DEFAULT_HEAD_DIM, _DEFAULT_HIDDEN_WIDTH, _DEFAULT_CONTEXT_FALLBACK = 128, 4096, 2048
_L2_CONTEXT_MIN, _L3_CONTEXT_MIN = 24576, 200000
_MIN_COLLECTIVE_BYTES, _DEFAULT_COLLECTIVE_BYTES, _RING_ALLREDUCE_FACTOR = 4, 4096, 2
_MIN_DCP_PARTIALS, _MIN_GEMM_RANK, _MIN_2D_RANK, _BLOCK_TABLE_PAIR_LEN = 2, 3, 2, 2
_LOWER_CACHE_MAXSIZE, _P50_Q, _P99_Q = 64, 0.50, 0.99
_SUBGRAPH_PLAN_SCHEMA = "mindie-bench-subgraph-plan/1"
_BENCH_PLAN_V2_SCHEMA = "mindie-bench-plan/2"
_OBSERVATION_SCHEMA, _OBSERVATION_V2_SCHEMA = "mindie-bench-observation/1", "mindie-bench-observation/2"
_RECEIPT_SCHEMA = "mindie-bench-receipt/1"
_SUBGRAPH_RUN_SCHEMA = "mindie-bench-subgraph-run/1"
_COMPUTE_ARCH_BY_SOC = {"A2": "npu_arch_2201", "A3": "npu_arch_2201", "A5": "npu_arch_3510"}
_TOPO_AXIS = r"(?:tp|pp|dp|ep|pcp|dcp)[0-9]+"
_TOPO_GRAMMAR = re.compile(rf"{_TOPO_AXIS}(?:_{_TOPO_AXIS})*")
_MLA_DECODE_RECIPES = {"npu_arch_2201": "ascend_paged_mla_decode_arch22", "npu_arch_3510": "ascend_paged_mla_decode_arch35",}
_TRIAL_SUFFIX_RE = re.compile(r"\.[^.]+\.t\d+$")
_L2_REGIME_TAGS = frozenset({"high_batch_decode_2d", "mtp_decode_2d", "chunked_prefill_2d"})
_SPARSE_INDEXER_FAMILIES = frozenset({"sparse_indexer", "lightning_indexer", "indexer"})
_GEMM_FAMILIES = frozenset({"gemm", "grouped_gemm", "gate_up_projection", "down_projection"})
_RESIDUAL_ADD_RECIPES = frozenset({"residual_add", "vector_add", "add"})
_COLLECTIVE_FAMILIES = frozenset({"dcp_allgather", "allgather", "allreduce", "alltoall", "reduce_scatter"})
_DCP_PACK_RECIPES = frozenset({"dcp_query_pack", "dcp_output_pack"})
_ABI_REJECT_STATUSES = frozenset({"unsupported_binding", "abi_rejected", "unmodeled"})
# Older profiler emitters name the timing lane after the clock or capture mode.
_TIMING_MODE_ALIASES = {"busy_union": TimingMode.STREAM_SATURATED, "event_busy_union": TimingMode.STREAM_SATURATED, "aclgraph": TimingMode.ACLGRAPH_REPLAY,}
_TIMING_CLOCKS = dict.fromkeys((TimingMode.EAGER, TimingMode.ACLGRAPH_REPLAY, TimingMode.SUPERKERNEL, TimingMode.TRACE_MSPROF),
    contracts.DEFAULT_CLOCK_OPERATOR,) | {TimingMode.STREAM_SATURATED: "busy_union"}
_HOST_FALLBACK_MODES = frozenset({"host_fallback", "perf_counter_host_fallback"})
_CAPTURE_SHAPE_KEYS = frozenset({"tokens", "sequences", "actual_sequences", "batch_size", "q_len", "query_tokens", "actual_q_len",
    "seq_len", "kv_len", "context_len", "page_count", "block_size", "block_table", "heads", "kv_heads", "head_dim", "latent", "rope", "width",
    "top_k", "topk", "sparse_count", "m", "n", "k", "e", "matrix_groups", "partial_count", "nbytes", "group_size",
    "dtype", "input_dtype", "weight_dtype", "output_dtype", "quant_mode", "quantization", "scale_dtype", "has_scales",
    "query_dtype", "cache_dtype", "query_layout", "input_layout", "paged", "parallel_topology", "batch_x_kv_heads",})

def parse_topo_options(topo: str) -> dict[str, int]:
    text = str(topo or "tp1").strip().lower()
    _require(bool(_TOPO_GRAMMAR.fullmatch(text)), f"parallel_topology_invalid:{topo}")
    contracts.validate_parallel_topology(text)
    axes = {token.rstrip("0123456789"): int(token.lstrip("abcdefghijklmnopqrstuvwxyz")) for token in text.split("_")}
    spec = ParallelSpec.from_mapping(axes)
    widths = {"tp": spec.tp, "pp": spec.pp, "dp": spec.dp, "ep": spec.ep, "pcp": spec.pcp, "dcp": spec.dcp}
    return {key: int(widths[key]) for key in axes}

def assign_plan_point_level(plan_doc: _Document, pt: _Document) -> str:
    raw_level = pt.get("level")
    explicit = str(raw_level).strip().upper() if raw_level is not None else ""
    if explicit:
        _require(explicit in contracts.STANDARD_LEVEL_BOUNDARY_KINDS, f"profiler_plan_level_invalid:{pt.get('point_id')}:{explicit}")
        return explicit
    if str(plan_doc.get("family") or "").strip() != "sku_suite" or str(pt.get("split") or "").strip().lower() != "heldout":
        return "L1"
    topo, tag, val = str(pt.get("parallel_topology") or "tp1").strip().lower(), str(pt.get("regime_tag") or ""), _as_int(pt.get("value") or 0)
    if topo != "tp1" or (tag == "off_grid_heldout" and val >= _L3_CONTEXT_MIN):
        return "L3"
    return "L2" if tag in _L2_REGIME_TAGS or (tag == "off_grid_heldout" and _L2_CONTEXT_MIN <= val < _L3_CONTEXT_MIN) else "L1"
def _page_count(kv_len: int, block_size: int = _MLA_BLOCK_SIZE) -> int:
    return max(1, (int(kv_len) + int(block_size) - 1) // int(block_size))
def _profile_hardware(sku: str, profile_override: ResolvedSkuProfile | None) -> Hardware:
    profile = whitebox_runner.resolve_sku_profile(sku, profile_override)
    if profile is None:
        raise ModelingError(f"unknown_sku_profile_for_lowering:{sku}")
    arch = str(profile.declaration["architecture"]).strip().upper()
    _require(arch in registered_soc_archs(), f"sku_profile_unsupported_architecture:{sku}:{arch}")
    hardware = whitebox_runner.materialize_sku_hardware(sku, profile_override=profile)
    preset = hardware.dies[0].compute_arch.preset
    if hardware.arch_family != arch or preset != _COMPUTE_ARCH_BY_SOC.get(arch, preset):
        raise ModelingError(f"sku_profile_inconsistent_architecture:{sku}:{arch}:{hardware.arch_family}:{preset}")
    return hardware
def _structural_mla_probe_config(*, indexed: bool = False, topk: int | None = None, hidden_size: int | None = None) -> _DocumentDict:
    base: _DocumentDict = {"model_type": "structural_mla", "intermediate_size": _MLA_DENSE_INTERMEDIATE, "kv_lora_rank": _MLA_LATENT_DIM, "qk_nope_head_dim": _MLA_HEAD_DIM, "qk_rope_head_dim": _MLA_ROPE_DIM, "v_head_dim": _MLA_HEAD_DIM, "vocab_size": _MLA_PROBE_VOCAB, "torch_dtype": "bfloat16"}
    if indexed:
        return {**base, "name": "structural-indexed-mla-probe", "hidden_size": int(hidden_size or _DEFAULT_HIDDEN_WIDTH), "num_hidden_layers": 1, "num_attention_heads": _INDEXER_ATTENTION_HEADS, "num_key_value_heads": _INDEXER_ATTENTION_HEADS, "q_lora_rank": _MLA_INDEX_Q_LORA_RANK, "_probe_index_topk": int(topk or _MLA_INDEX_DEFAULT_TOPK)}
    return {**base, "name": "structural-mla-probe", "hidden_size": int(hidden_size or _MLA_HIDDEN_WIDTH), "num_hidden_layers": _MLA_PROBE_LAYERS, "num_attention_heads": _DEFAULT_ATTENTION_HEADS, "num_key_value_heads": 1, "n_routed_experts": _MOE_EXPERT_BANK, "n_shared_experts": _MLA_SHARED_EXPERTS, "num_experts_per_tok": _MOE_TOPK_EXPERTS, "moe_intermediate_size": _MLA_MOE_INTERMEDIATE, "first_k_dense_replace": _MLA_FIRST_K_DENSE_REPLACE}
def _refresh_probe_single_spine(case_dict: _DocumentDict, *, indexed: bool, index_dtype: str) -> _DocumentDict:
    from mindie_agent.sim.compose import resolve_case_contracts
    rt = _copy_document(case_dict.get("runtime") or {})
    runtime_fields = _copy_document(rt.get("metadata") or {})
    ss = _copy_document(runtime_fields.get("single_spine") or {})
    ci = ss.get("contract_inputs")
    if not isinstance(ci, Mapping):
        return case_dict
    ci_copy = dict(ci)
    if indexed:
        ci_copy["requested_options"] = {**_copy_document(ci_copy.get("requested_options") or {}), "indexer_kv_dtype": index_dtype}
    ss["contract_inputs"] = ci_copy
    updated = {**case_dict, "runtime": {**rt, "metadata": {**runtime_fields, "single_spine": ss}}}
    sc, qp, lp = resolve_case_contracts(updated)
    if qp is not None and lp is not None:
        ss.update({"quant_plan_digest": qp.plan_digest, "quant_provenance": qp.provenance, "kv_cache_abi_count": len(qp.kv_cache_abi), "index_cache_abi_count": len(qp.index_cache_abi), "recurrent_state_abi_count": len(qp.recurrent_state_abi), "prepared_weights": [i.allocation_id for i in qp.prepared_weights], "packed_groups_count": len(qp.packed_groups), "lowering_plan_digest": lp.plan_digest, "allowed_rewrite_tracks": list(lp.allowed_rewrite_tracks), "recipe_bindings_count": len(lp.recipe_bindings), "scenario_contract_digest": sc.digest() if sc is not None else ""})
    return updated
def _compose_structural_probe_case(sku: str, topo_opts: _Document, *, indexed: bool = False,
    topk: int | None = None, hidden_size: int | None = None, single_layer: bool = False, index_dtype: str = "bf16",
    index_head_dim: int | None = None, profile_override: ResolvedSkuProfile | None = None,) -> _DocumentDict:
    cfg = _structural_mla_probe_config(indexed=indexed, topk=topk, hidden_size=hidden_size)
    idx_topk = _as_int(cfg.pop("_probe_index_topk", _MLA_INDEX_DEFAULT_TOPK))
    raw: _DocumentDict = whitebox_runner.compose_onboarding_case(cfg, sku, profile_override=profile_override, **dict(topo_opts))
    model = _copy_document(raw["model"])
    if indexed:
        idx_dim = int(index_head_dim or _DEFAULT_HEAD_DIM)
        model["mla"] = {**_copy_document(model.get("mla") or {}), "index_topk": idx_topk, "index_head_dim": idx_dim, "index_n_heads": _INDEXER_ATTENTION_HEADS}
        model["quant"] = {**_copy_document(model.get("quant") or {}), "index_dtype": index_dtype}
        lp0 = _copy_document(_first_layer(model["layer_plans"]))
        lp0.update({"indexer": True, "index_heads": _INDEXER_ATTENTION_HEADS, "index_dim": idx_dim, "index_topk": idx_topk, "owns_index_k": True, "owns_topk": True})
        model["layer_plans"] = [lp0]
    if single_layer:
        model["layers"], model["body_layers"], model["layer_plans"] = 1, 1, list(_wire_items(model["layer_plans"]))[:1]
    out_case = {**raw, "model": model}
    return _refresh_probe_single_spine(out_case, indexed=indexed, index_dtype=index_dtype) if indexed or single_layer else out_case
def _materialize_one_layer_case(sku: str, topo: str, sim_case_json: str, *, profile_override: ResolvedSkuProfile | None,) -> Case:
    from mindie_agent.sim.prediction.structure import parse_case
    topo_opts = parse_topo_options(topo)
    if sim_case_json:
        raw_sc: _ProfilerJson = json.loads(sim_case_json)
        if not isinstance(raw_sc, Mapping):
            raise ModelingError("profiler_sim_case_invalid_mapping")
        raw: _DocumentDict
        if "compose_model" in raw_sc:
            opts = {**topo_opts, **_copy_document(raw_sc.get("compose_options") or {})}
            hardware = str(raw_sc.get("compose_hardware", sku))
            profile = profile_override if hardware == sku else None
            raw = whitebox_runner.compose_onboarding_case(raw_sc["compose_model"], hardware, profile_override=profile, **opts)
            overrides = raw_sc.get("model_overrides")
            if isinstance(overrides, Mapping) and overrides:
                raw = whitebox_runner.WhiteboxSpineRunner._apply_model_overrides(raw, overrides)
        else:
            raw = dict(raw_sc)
        model = _copy_document(raw["model"])
        model["layers"], model["body_layers"], model["layer_plans"] = 1, 1, list(_wire_items(model["layer_plans"]))[:1]
        return parse_case({**raw, "model": model})
    return parse_case(_compose_structural_probe_case(sku, topo_opts, single_layer=True, profile_override=profile_override))

_OneLayerLowering: typing.TypeAlias = Callable[[str, "ResolvedSkuProfile | None", str, "Phase", int, int, int, str], tuple[_LoweredOp, ...],]
_cache_one_layer: Callable[[_OneLayerLowering], _OneLayerLowering] = lru_cache(maxsize=_LOWER_CACHE_MAXSIZE)

@_cache_one_layer
def _lower_one_layer_cached(sku: str, profile_override: ResolvedSkuProfile | None, topo: str, phase: Phase, q_tok: int, ctx_len: int, seqs: int, sim_case_json: str,
) -> tuple[_LoweredOp, ...]:
    from mindie_agent.sim.hub.lowering.types import node_dtype, node_link_bytes, node_shape
    from mindie_agent.sim.prediction.fusion_regions import node_matrix_shape
    from mindie_agent.sim.schema.step import StepRequest
    case = _materialize_one_layer_case(sku, topo, sim_case_json, profile_override=profile_override)
    step_req = StepRequest(phase=phase, tokens=int(q_tok), context=int(ctx_len), sequences=int(seqs), scope="body")
    profile = profile_override if case.machine.sku == sku else None
    _spine, compiled = whitebox_runner.compile_onboarding_plan(case, step_req, profile_override=profile)
    physical = compiled.physical_plan
    replica, nodes = compiled.logical_nodes[0]
    kernels = {kernel.occurrence_key[-1]: kernel for _, rank_kernels in physical.kernels_by_rank for kernel in rank_kernels
        if kernel.occurrence_key[0] == replica}
    out: list[_LoweredOp] = []
    for node in nodes:
        _require(node.op_id in kernels, f"profiler_physical_occurrence_missing:{node.op_id}")
        abi = derive_modeled_abi_invocation(kernels[node.op_id]).invocation
        family = str(node.semantic_kind)
        op_dt = (
            node.quant.compute_dtype.value.value
            if family in _GEMM_FAMILIES and node.quant.compute_dtype.present
            else node_dtype(node)
        ).strip().lower()
        _require(bool(op_dt), f"lowered_op_missing_dtype:{node.op_id}")
        lowering = node.execution.lowering
        view = node.execution.attention.attention_tensor_view
        contract = node.execution.attention.attention_contract
        geometry = contract.value.geometry if contract.present else None
        layout = view.value.output.value.layout if view.present and view.value.output.present else None
        local_shape = (node_matrix_shape(node) or node_shape(node)) if family in _GEMM_FAMILIES else node_shape(node)
        out.append({
            "op_id": str(node.op_id), "family": family, "recipe": lowering.implementation.text_or(""),
            "abi_invocation": contracts._compact_invocation(abi),
            "dtype": op_dt, "quant_mode": geometry.fa_quant_mode if geometry is not None else node.quant.linear_method.value_or("none"),
            "local_shape": tuple(int(x) for x in local_shape),
            "deps": tuple(str(d) for d in node.data_deps), "link_bytes": int(round(node_link_bytes(node))),
            "matrix_groups": lowering.matrix_weight_bank_groups.value_or(0) or lowering.matrix_groups.value_or(1),
            "matrix_group_rows": lowering.matrix_group_rows,
            "group_axis": node.sharding.group_axis.value.value if node.sharding.group_axis.present else "",
            "query_layout": whitebox_runner._attention_query_layout(node),
            "cache_layout": geometry.kv_layout if geometry is not None else "",
            "output_layout": layout.value.format if layout is not None and layout.present else "",
            "kv_len": whitebox_runner._attention_kv_length(node) or 0,
            "page_count": whitebox_runner._attention_page_count(node) or 0,
            "partial_count": whitebox_runner._attention_partial_count(node) or 0,
        })
    return tuple(out)
def _lower_one_layer_step_ops(sku: str, topo: str, phase: Phase, q_tok: int, ctx_len: int, seqs: int,
    *, sim_case: _Document | None = None, profile_override: ResolvedSkuProfile | None = None,) -> tuple[_LoweredOp, ...]:
    profile = whitebox_runner.resolve_sku_profile(sku, profile_override)
    if profile is None:
        raise ModelingError(f"unknown_sku_profile_for_lowering:{sku}")
    sc_json = contracts.canonical_json_bytes(sim_case).decode("utf-8") if sim_case is not None else ""
    return _lower_one_layer_cached(sku, profile, topo, phase, q_tok, ctx_len, seqs, sc_json)
def _lowered_collective_node(nid: str, oid: str, fam: str, rec: str, dt: str, op_rec: _LoweredOp,
    *, arch: str, topo_opts: Mapping[str, int],) -> tuple[_DocumentDict, _DocumentDict]:
    tp, dcp = max(1, int(topo_opts.get("tp", 1))), max(1, int(topo_opts.get("dcp", 1)))
    pcp = max(1, int(topo_opts.get("pcp", 1)))
    raw_link = int(op_rec.get("link_bytes") or 0)
    grp_axis = "dcp" if fam == "dcp_allgather" else (str(op_rec.get("group_axis") or "") or ("dcp" if "dcp" in rec else ("pcp" if "pcp" in rec else "tp")))
    grp_sz = dcp if grp_axis in {"dcp", "cp"} else (pcp if grp_axis == "pcp" else tp)
    _pf, _pr, bld, impl = contracts.resolve_onboarding_builder_and_abi(arch, fam)
    if fam in {"dcp_allgather", "allgather"}:
        nbytes = max(_MIN_COLLECTIVE_BYTES, (raw_link // max(1, grp_sz - 1)) if raw_link > 0 else _DEFAULT_COLLECTIVE_BYTES)
    elif fam == "allreduce":
        nbytes = max(_MIN_COLLECTIVE_BYTES, ((raw_link * grp_sz) // max(1, _RING_ALLREDUCE_FACTOR * (grp_sz - 1))) if (raw_link > 0 and grp_sz > 1) else (raw_link or _DEFAULT_COLLECTIVE_BYTES))
    else:
        nbytes = max(_MIN_COLLECTIVE_BYTES, raw_link or _DEFAULT_COLLECTIVE_BYTES)
    return (
        {"node_id": nid, "op_id": oid, "kind": "collective", "op": bld, "builder": bld, "family": fam, "recipe": rec, "implementation": impl, "dtype": dt, "group": grp_axis, "group_size": grp_sz, "nbytes": nbytes, "shape": {"dtype": dt, "nbytes": nbytes, "group_size": grp_sz}},
        {"op_id": oid, "family": fam, "recipe": rec, "builder": bld, "dtype": dt, "nbytes": nbytes, "group_size": grp_sz},)
def _profiler_node(identity: _Document, builder: str, impl: str, shape: _Document,
    *, binding_fields: _Document | None = None, **fields: _ProfilerJson,) -> tuple[_DocumentDict, _DocumentDict]:
    node = {**identity, "kind": "operator", "op": builder, "builder": builder, "implementation": impl, "shape": shape, **fields}
    binding = {key: identity[key] for key in ("op_id", "family", "recipe")}
    return node, {**binding, "builder": builder, **(binding_fields or {})}

_LOWERED_SHAPE_AXES = {"gemm": ("m", "n", "k"), "attention_merge": ("tokens", "heads", "head_dim"),}

def _lowered_op_to_profiler_node(pid: str, op_rec: _LoweredOp, *, attn_shape: _Document, total_tokens: int,
    local_heads: int, topo_opts: Mapping[str, int], arch: str = "A2",) -> tuple[_DocumentDict, _DocumentDict]:
    oid, fam, rec, loc = str(op_rec["op_id"]), str(op_rec["family"]), str(op_rec["recipe"]), tuple(op_rec["local_shape"])
    dt = str(op_rec.get("dtype") or "").strip().lower()
    _require(bool(dt), f"lowered_op_missing_dtype:{oid}")
    resolve_builder = contracts.resolve_onboarding_builder_and_abi
    nid = f"{pid}:{oid}"
    identity = {"node_id": nid, "op_id": oid, "family": fam, "recipe": rec, "dtype": dt}
    if fam == "attention":
        sh = dict(attn_shape)
        if op_rec["kv_len"] > 0:
            sh["seq_len"] = sh["kv_len"] = int(op_rec["kv_len"])
            sh["page_count"] = int(op_rec["page_count"]) or _page_count(int(op_rec["kv_len"]))
        if op_rec["query_layout"]:
            sh.update(query_layout=op_rec["query_layout"], input_layout=op_rec["query_layout"],
                      cache_layout=op_rec["cache_layout"] or "PA_BSND", output_layout=op_rec["output_layout"] or "NBSD")
        impl = resolve_builder(arch, "attention")[3]
        layout = sh.get("query_layout", "TND")
        fields = {"paged": True, "heads": sh["heads"], "kv_heads": _as_int(sh.get("kv_heads", 1)),
                  "latent": _MLA_LATENT_DIM, "rope": _MLA_ROPE_DIM, "kv_len": sh["seq_len"], "page_count": sh["page_count"], "query_layout": layout}
        return _profiler_node(identity, "absorbed_mla", impl, sh, binding_fields=fields, paged=True, layout=layout)
    if fam in _GEMM_FAMILIES and len(loc) >= _MIN_GEMM_RANK:
        geometry = dict(zip(_LOWERED_SHAPE_AXES["gemm"], map(int, loc[:_MIN_GEMM_RANK]), strict=True))
        m_d, mg = geometry["m"], max(1, int(op_rec["matrix_groups"]))
        qm = str(op_rec.get("quant_mode") or "none").strip().lower()
        grouped = mg > 1
        builder = "grouped_matmul" if grouped else "matmul"
        impl = resolve_builder(arch, "grouped_gemm" if grouped else "gemm")[3]
        grouping: _DocumentDict = {}
        if grouped:
            raw_gl = op_rec.get("matrix_group_rows") or ()
            q_base, q_rem = divmod(max(0, m_d), mg)
            glist = [int(x) for x in raw_gl] if (len(raw_gl) == mg and sum(int(x) for x in raw_gl) == max(0, m_d)) else ([q_base + 1] * q_rem + [q_base] * (mg - q_rem))
            grouping = {"group_list": glist, "group_list_type": 1}
        matrix_shape: _DocumentDict = {**geometry, **({"e": mg} if grouped else {}), "matrix_groups": mg, "dtype": dt}
        node_identity = {**identity, "family": "grouped_gemm", "recipe": builder} if grouped else identity
        fields = {"family": fam, "recipe": rec, "dtype": dt, "quant_mode": qm, **geometry, "matrix_groups": mg}
        return _profiler_node(node_identity, builder, impl, matrix_shape, binding_fields=fields, **grouping)
    if fam in {"rmsnorm", "add_rmsnorm", "swiglu"} or (fam == "elementwise" and rec in _DCP_PACK_RECIPES | _RESIDUAL_ADD_RECIPES):
        toks = int(loc[0]) if fam != "elementwise" and len(loc) >= _MIN_2D_RANK else total_tokens
        width = int(loc[-1]) if loc else _MLA_HIDDEN_WIDTH
        if fam == "elementwise" and rec in _RESIDUAL_ADD_RECIPES:
            bld, impl = "vector_add", "torch.add"
        else:
            _, _, bld, impl = resolve_builder(arch, rec if fam == "elementwise" else fam)
        return _profiler_node(identity, bld, impl, {"tokens": toks, "width": width}, binding_fields={"width": width})
    if fam == "elementwise" and rec == "rotary":
        impl = resolve_builder(arch, "rotary")[3]
        shape = {"tokens": total_tokens, "heads": local_heads, "head_dim": _MLA_ROPE_DIM}
        return _profiler_node(identity, "rotary_embedding", impl, shape)
    if fam == "kv_compress_epilog":
        toks = int(loc[0]) if len(loc) >= _MIN_2D_RANK else total_tokens
        bw = int(loc[-1]) if loc else (_MLA_LATENT_DIM + _MLA_ROPE_DIM) * _MLA_BF16_BYTES
        ew = max(1, int(bw / dtype_bytes(dt)))
        impl = resolve_builder(arch, "kv_compress_epilog")[3]
        return _profiler_node(identity, fam, impl, {"tokens": toks, "width": ew, "byte_width": bw}, binding_fields={"dtype": dt, "width": ew})
    if fam in _COLLECTIVE_FAMILIES:
        return _lowered_collective_node(nid, oid, fam, rec, dt, op_rec, arch=arch, topo_opts=topo_opts)
    if fam == "attention_merge":
        axes = _LOWERED_SHAPE_AXES[fam]
        dims = map(int, loc[:_MIN_GEMM_RANK]) if len(loc) >= _MIN_GEMM_RANK else (total_tokens, local_heads, _MLA_LATENT_DIM)
        dcp = max(1, int(topo_opts.get("dcp", 1)))
        partials = int(op_rec.get("partial_count") or 0) or max(_MIN_DCP_PARTIALS, dcp)
        impl = resolve_builder(arch, fam)[3]
        merge_fields: _DocumentDict = {"dtype": dt, "partial_count": partials}
        merge_shape: _DocumentDict = {**dict(zip(axes, dims, strict=True)), "kv_heads": 1, **merge_fields}
        return _profiler_node(identity, "dcp_lse_attention_merge", impl, merge_shape, binding_fields=merge_fields)
    if fam in _SPARSE_INDEXER_FAMILIES:
        impl = resolve_builder(arch, "indexer")[3]
        shape = {"tokens": total_tokens, "heads": _INDEXER_ATTENTION_HEADS, "head_dim": _DEFAULT_HEAD_DIM}
        return _profiler_node({**identity, "family": "indexer"}, "lightning_indexer", impl, shape, binding_fields={"dtype": dt})
    # The legacy positional construction of this keyword-only error raised TypeError.
    raise TypeError("UnmodeledCapabilityError.__init__() takes 1 positional argument but 2 were given")
def _resolve_family_shape(pbld: str, *, tok_val: int, width: int, tp: int, ep: int,
    local_heads: int, topo: str, topo_opts: _Document,) -> tuple[_DocumentDict, _Document]:
    """Build the shape dict and adjusted topo options for a registered family binding."""
    shape: _DocumentDict
    if pbld == "matmul":
        shape = {"tokens": tok_val, "m": tok_val, "n": width, "k": max(1, width // tp), "dtype": "bf16"}
    elif pbld == "grouped_matmul":
        loc_e = max(1, _MOE_EXPERT_BANK // ep)
        shape = {"tokens": tok_val, "m": tok_val * _MOE_TOPK_EXPERTS, "n": max(1, _MOE_GATE_UP_WIDTH // tp),
                 "k": width, "e": loc_e, "matrix_groups": loc_e, "dtype": "bf16"}
    elif pbld == "rotary_embedding":
        shape = {"tokens": tok_val, "heads": local_heads, "head_dim": _DEFAULT_HEAD_DIM}
    else:
        shape = {"tokens": tok_val, "width": width}
    shape["parallel_topology"] = topo
    if pbld in {"matmul", "grouped_matmul"}:
        topo_opts = {**topo_opts, "graph_capture_mode": "none"}
    return shape, topo_opts
def _structural_width_for_point(plan_doc: _Document, pt: _Document, *, sim_fam: str, custom_sim: _Document | None,) -> int:
    for src in (pt, plan_doc):
        for key in ("hidden_size", "width"):
            if value := src.get(key):
                return _as_int(value)
    mdl = custom_sim.get("model") if isinstance(custom_sim, Mapping) else None
    if isinstance(mdl, Mapping) and (width := mdl.get("hidden_size") or mdl.get("hidden")):
        return _as_int(width)
    return _DEFAULT_HIDDEN_WIDTH if sim_fam in {"indexer", "layernorm", "rotary"} else _MLA_HIDDEN_WIDTH
def _point_local_kv_heads(plan_doc: _Document, pt: _Document, custom_sim: _Document | None, tp: int) -> int:
    for src in (pt, plan_doc):
        if (v := _int_from(src, "local_kv_heads", "kv_heads")) is not None and v >= 1:
            return v
    mdl = custom_sim.get("model") if isinstance(custom_sim, Mapping) else None
    if isinstance(mdl, Mapping) and (raw_kv := _int_from(mdl, "num_kv_heads", "num_key_value_heads", "kv_heads")) is not None and raw_kv >= 1:
        from mindie_agent.sim.schema.parallel import local_kv_heads as compute_local_kv_heads
        return int(compute_local_kv_heads(raw_kv, tp))
    return 1
def _bxkv_seqs(val: int, local_kv: int, pt: _Document) -> int:
    if val < 1 or val % local_kv != 0:
        raise ModelingError(f"profiler_batch_x_kv_heads_indivisible:{pt.get('point_id') or 'pt'}:target={val}:local_kv={local_kv}")
    return val // local_kv

def resolve_point_binding_and_shape(plan_doc: _Document, pt: _Document, *, sku: str, profile_override: ResolvedSkuProfile | None = None,
) -> tuple[str, str, str, str, str, _DocumentDict, _DocumentDict]:
    hardware = _profile_hardware(sku, profile_override)
    arch = hardware.arch_family
    plan_family = str(plan_doc.get("family") or "rmsnorm").strip()
    axis, val = str(pt.get("axis") or "context_len").strip(), _as_int(pt["value"])
    batch, q_tok = max(1, _as_int(pt.get("batch_size", 1))), max(1, _as_int(pt.get("query_tokens", 1)))
    topo = str(pt.get("parallel_topology") or "tp1").strip()
    topk_val = _as_int(pt["topk"]) if pt.get("topk") is not None else None
    is_abi_reject = str(pt.get("split") or "").strip().lower() == "abi_rejection"
    topo_opts: _Document = parse_topo_options(topo)
    tp, dcp, pcp, ep = max(1, _as_int(topo_opts.get("tp", 1))), max(1, _as_int(topo_opts.get("dcp", 1))), max(1, _as_int(topo_opts.get("pcp", 1))), max(1, _as_int(topo_opts.get("ep", 1)))
    local_heads = max(1, _DEFAULT_ATTENTION_HEADS // tp)
    level = assign_plan_point_level(plan_doc, pt)
    raw_custom = pt.get("sim_case") or plan_doc.get("sim_case")
    custom_sim: _Document | None = raw_custom if isinstance(raw_custom, Mapping) else None
    local_kv = _point_local_kv_heads(plan_doc, pt, custom_sim, tp)
    probe_indexed, probe_single_layer, probe_hidden, idx_dt = False, False, None, "bf16"
    if topk_val is not None or plan_family in _SPARSE_INDEXER_FAMILIES:
        custom_model = custom_sim.get("model") if custom_sim is not None else None
        custom_quant = custom_model.get("quant") if isinstance(custom_model, Mapping) else None
        cm_q: _Document = custom_quant if isinstance(custom_quant, Mapping) else {}
        exp_dt = str(pt.get("query_dtype") or pt.get("cache_dtype") or plan_doc.get("query_dtype") or plan_doc.get("cache_dtype") or cm_q.get("index_dtype") or "").strip().lower()
        is_q_idx = (exp_dt in {"int8", "fp8", "fp8_e4m3"}) if exp_dt else (plan_family == "sparse_indexer" and arch == "A5")
        idx_dt = (exp_dt if exp_dt in {"int8", "fp8_e4m3"} else "fp8_e4m3") if is_q_idx else "bf16"
        pfam, prec, pbld, impl = contracts.resolve_onboarding_builder_and_abi(arch, "indexer", prefer_quant_indexer=is_q_idx)
        sim_fam, probe_indexed = "indexer", True
        ctx_len = val if axis == "context_len" else max(val, _DEFAULT_CONTEXT_FALLBACK)
        kv_len = ctx_len if is_abi_reject else (ctx_len + q_tok)
        shape: _DocumentDict = {"tokens": max(1, batch * q_tok), "heads": _INDEXER_ATTENTION_HEADS, "kv_heads": 1, "head_dim": _DEFAULT_HEAD_DIM, "seq_len": kv_len, "kv_len": kv_len, "context_len": ctx_len, "batch_size": batch, "sequences": batch, "query_tokens": q_tok, "q_len": q_tok, "query_dtype": idx_dt, "cache_dtype": idx_dt, "input_layout": "TND", "query_layout": "TND", "parallel_topology": topo}
        if topk_val is not None:
            shape.update({"top_k": topk_val, "sparse_count": topk_val, "enforce_exact_topk": True})
    elif (plan_family == "sku_suite" and axis in {"context_len", "batch_x_kv_heads"}) or plan_family == "attention":
        is_single_q_local = q_tok == 1 and tp == 1 and dcp == 1 and pcp == 1
        preset = hardware.dies[0].compute_arch.preset
        attn_rec = _MLA_DECODE_RECIPES.get(preset) if is_single_q_local else "latent_attention0"
        if attn_rec is None:
            raise ModelingError(f"sku_profile_unsupported_decoder_architecture:{sku}:{preset}")
        pfam, prec, pbld = ("attention", attn_rec, "absorbed_mla")
        impl = contracts.resolve_onboarding_builder_and_abi(arch, "attention")[3]
        sim_fam = "attention"
        ctx_len = val if axis == "context_len" else _DEFAULT_CONTEXT_FALLBACK
        seqs = _bxkv_seqs(val, local_kv, pt) if axis == "batch_x_kv_heads" else batch
        kv_len = ctx_len + q_tok
        if dcp > 1:
            la = next((o for o in _lower_one_layer_step_ops(sku, topo, "prefill" if q_tok > 1 else "decode", q_tok, ctx_len, seqs, sim_case=custom_sim, profile_override=profile_override) if o["family"] == "attention"), None)
            if la and len(la["local_shape"]) >= _MIN_2D_RANK:
                kv_len = int(la["local_shape"][1])
        qlay = "BNSD" if is_single_q_local else "TND"
        shape = {"tokens": max(1, seqs * q_tok), "sequences": seqs, "batch_size": batch, "query_tokens": q_tok, "q_len": q_tok, "seq_len": kv_len, "kv_len": kv_len, "context_len": ctx_len, "page_count": _page_count(kv_len), "heads": local_heads, "kv_heads": local_kv, "head_dim": _MLA_LATENT_DIM, "latent": _MLA_LATENT_DIM, "kv_lora_rank": _MLA_LATENT_DIM, "rope": _MLA_ROPE_DIM, "qk_rope_head_dim": _MLA_ROPE_DIM, "block_size": _MLA_BLOCK_SIZE, "paged": True, "query_layout": qlay, "input_layout": qlay, "cache_layout": "PA_BSND", "output_layout": "NBSD" if is_single_q_local else "TND", "parallel_topology": topo}
        if axis == "batch_x_kv_heads":
            shape["batch_x_kv_heads"] = val
        probe_single_layer = level == "L3" and plan_family == "sku_suite"
    elif plan_family == "sku_suite":
        pfam, prec, pbld, impl = contracts.resolve_onboarding_builder_and_abi(arch, "rmsnorm")
        sim_fam = "rmsnorm"
        shape = {"tokens": val, "width": _MLA_HIDDEN_WIDTH, "parallel_topology": topo}
    elif contracts.is_onboarding_family(plan_family):
        pfam, prec, pbld, impl = contracts.resolve_onboarding_builder_and_abi(arch, plan_family)
        sim_fam = pfam
        width = _structural_width_for_point(plan_doc, pt, sim_fam=sim_fam, custom_sim=custom_sim)
        probe_hidden = width
        tok_val = val if axis == "tokens" else max(1, (_bxkv_seqs(val, local_kv, pt) if axis == "batch_x_kv_heads" else batch) * q_tok)
        shape, topo_opts = _resolve_family_shape(pbld, tok_val=tok_val, width=width, tp=tp, ep=ep, local_heads=local_heads, topo=topo, topo_opts=topo_opts,)
    else:
        pfam, prec, pbld, impl, sim_fam = plan_family, plan_family, "", str(plan_doc.get("target_id") or plan_family), plan_family
        shape = {"tokens": val if axis == "tokens" else max(1, batch * q_tok), "width": _structural_width_for_point(plan_doc, pt, sim_fam=sim_fam, custom_sim=custom_sim), "parallel_topology": topo}
    if custom_sim is not None:
        sim_case = dict(custom_sim)
    else:
        ln_probe = (sim_fam == "layernorm")
        sim_case = _compose_structural_probe_case(sku, topo_opts, indexed=(probe_indexed or ln_probe), topk=topk_val if (probe_indexed and not is_abi_reject) else None,
            hidden_size=probe_hidden, single_layer=(probe_single_layer or ln_probe),
            index_dtype=idx_dt, index_head_dim=(probe_hidden if ln_probe else None), profile_override=profile_override,)
    return pfam, prec, pbld, impl, sim_fam, shape, sim_case
def _planned_dtype(shape: _Document, sim_case: _Document | None) -> str:
    declared = shape.get("dtype") or shape.get("query_dtype")
    if declared is None and sim_case is not None:
        from mindie_agent.sim.prediction.structure import parse_case
        declared = parse_case(sim_case).model.activation_dtype
    _require(bool(declared), "profiler_plan_dtype_missing")
    return str(declared).strip().lower()
def _attention_probe_id(recipe: str) -> str:
    return "s0.l0.paged_mla_decode" if recipe in _MLA_DECODE_RECIPES.values() else "s0.l0.latent_attention0"
def _build_case_nodes(pid: str, *, sku: str, pt: _Document, level: str, pfam: str, prec: str, pbld: str, impl: str, shape: _Document, topo_opts: Mapping[str, int],
    sim_case: _Document | None = None, profile_override: ResolvedSkuProfile | None = None,
) -> tuple[list[_DocumentDict], list[_DocumentDict], list[_DocumentDict], list[str]]:
    arch = _profile_hardware(sku, profile_override).arch_family
    total_tokens = max(1, _as_int(shape.get("tokens", 1)))
    local_heads = max(1, _as_int(shape.get("heads", _DEFAULT_ATTENTION_HEADS // max(1, int(topo_opts.get("tp", 1))))))
    node_dt = _planned_dtype(shape, sim_case)
    if level == "L1" or pbld != "absorbed_mla":
        node: _DocumentDict = {"node_id": f"{pid}:op0", "kind": "operator", "op": pbld or prec, "family": pfam, "recipe": prec, "implementation": impl, "dtype": node_dt, "shape": dict(shape)}
        if pbld:
            node["builder"] = pbld
        if pbld in {"absorbed_mla", "fused_infer_attention"}:
            node["paged"] = True
        if layout := shape.get("query_layout"):
            node["layout"] = str(layout)
        return [node], [], [], []
    nodes: list[_DocumentDict]
    nbs: list[_DocumentDict]
    if level == "L2":
        attn_id = _attention_probe_id(prec)
        v_m = total_tokens * local_heads
        gmm_impl = contracts.resolve_onboarding_builder_and_abi(arch, "grouped_gemm")[3]
        nodes = [
            {"node_id": f"{pid}:{attn_id}", "op_id": attn_id, "kind": "operator", "op": pbld, "builder": pbld, "family": pfam, "recipe": prec, "implementation": impl, "dtype": node_dt, "paged": True, "layout": str(shape.get("query_layout") or "TND"), "shape": dict(shape)},
            {"node_id": f"{pid}:s0.l0.v_expand", "op_id": "s0.l0.v_expand", "kind": "operator", "op": "grouped_matmul", "builder": "grouped_matmul", "family": "grouped_gemm", "recipe": "grouped_matmul", "implementation": gmm_impl, "dtype": node_dt, "group_list": [total_tokens] * local_heads, "group_list_type": 1, "shape": {"m": v_m, "n": _MLA_HEAD_DIM, "k": _MLA_LATENT_DIM, "e": local_heads, "matrix_groups": local_heads, "dtype": node_dt}},
        ]
        nbs = [
            {"op_id": attn_id, "family": "attention", "recipe": prec, "builder": pbld, "paged": True, "heads": local_heads, "kv_heads": _as_int(shape.get("kv_heads", 1)), "latent": _MLA_LATENT_DIM, "rope": _MLA_ROPE_DIM, "kv_len": _as_int(shape["seq_len"]), "page_count": _as_int(shape["page_count"]), "query_layout": str(shape.get("query_layout") or "TND")},
            {"op_id": "s0.l0.v_expand", "family": "gemm", "recipe": "v_expand", "builder": "grouped_matmul", "dtype": node_dt, "quant_mode": "none", "m": v_m, "n": _MLA_HEAD_DIM, "k": _MLA_LATENT_DIM, "matrix_groups": local_heads},
        ]
        return nodes, [{"from": f"{pid}:{attn_id}", "to": f"{pid}:s0.l0.v_expand", "kind": "data"}], nbs, [attn_id, "s0.l0.v_expand"]
    lowered = _lower_one_layer_step_ops(sku, str(pt.get("parallel_topology") or "tp1"),
        "prefill" if _as_int(pt.get("query_tokens", 1)) > 1 else "decode", max(1, _as_int(pt.get("query_tokens", 1))),
        _as_int(shape.get("context_len", pt["value"])), max(1, _as_int(shape.get("sequences", pt.get("batch_size", 1)))),
        sim_case=sim_case, profile_override=profile_override,)
    op_ids = {r["op_id"] for r in lowered}
    edges: list[_DocumentDict]
    nodes, edges, nbs, tids = [], [], [], []
    for rec in lowered:
        nd, nb = _lowered_op_to_profiler_node(pid, rec, attn_shape=shape, total_tokens=total_tokens, local_heads=local_heads, topo_opts=topo_opts, arch=arch)
        nodes.append({**nd, "abi_invocation": rec["abi_invocation"]})
        nbs.append(nb)
        tids.append(rec["op_id"])
        edges.extend({"from": f"{pid}:{d}", "to": f"{pid}:{rec['op_id']}", "kind": "stream"} for d in rec["deps"] if d in op_ids)
    return nodes, edges, nbs, tids

def resolve_point_measured_binding(plan_doc: _Document, pt: _Document, *, sku: str, profile_override: ResolvedSkuProfile | None = None) -> _PointBinding:
    with temporary_scaffold_profile(sku, profile_override):
        pfam, prec, pbld, impl, sim_fam, shape, sim_case = resolve_point_binding_and_shape(plan_doc, pt, sku=sku, profile_override=profile_override)
        level = assign_plan_point_level(plan_doc, pt)
        topo_opts = parse_topo_options(str(pt.get("parallel_topology") or "tp1"))
        pid = str(pt.get("point_id") or "pt")
        has_custom = isinstance(pt.get("sim_case") or plan_doc.get("sim_case"), Mapping)
        target_op_id = (_attention_probe_id(prec) if sim_fam == "attention"
            else ("s0.l0.norm1" if sim_fam == "rmsnorm" else ("" if (sim_fam == "indexer" and has_custom) else ("s0.l0.index_lightning" if sim_fam == "indexer" else ("s0.l1.expert_up" if pbld == "grouped_matmul" else ("s0.l0.output" if pbld == "matmul" else "")))))
        )
        _nodes, _edges, nbs, tids = _build_case_nodes(pid, sku=sku, pt=pt, level=level, pfam=pfam, prec=prec, pbld=pbld, impl=impl,
            shape=shape, topo_opts=topo_opts, sim_case=sim_case, profile_override=profile_override,)
    binding: _DocumentDict = {"builder": pbld, "family": sim_fam, "recipe": prec, "implementation": impl, "target_op_id": target_op_id}
    for k in ("paged", "heads", "kv_heads", "head_dim", "latent", "rope", "width", "kv_len", "page_count", "query_layout", "input_layout", "query_dtype", "cache_dtype", "sparse_count", "topk", "dtype", "m", "n", "k", "matrix_groups"):
        if k in shape:
            binding[k] = shape[k]
    if pbld in {"matmul", "grouped_matmul"} or sim_fam in _GEMM_FAMILIES:
        gemm_dt = str(shape.get("dtype") or "").strip().lower()
        _require(bool(gemm_dt), f"gemm_binding_dtype_missing:{pid}")
        binding["dtype"] = gemm_dt
        binding.setdefault("weight_dtype", str(shape.get("weight_dtype") or gemm_dt).strip().lower())
        binding.setdefault("quant_mode", str(shape.get("quant_mode") or "none").strip().lower())
        binding.setdefault("matrix_groups", _as_int(shape.get("matrix_groups") or shape.get("e") or 1))
    binding.update((key, values) for key, values in (("node_bindings", nbs), ("timed_op_ids", tids)) if values)
    return {"level": level, "phase": "prefill" if _as_int(pt.get("query_tokens", 1)) > 1 else "decode", "target_family": sim_fam, "target_op_id": target_op_id, "target_op_ids": list(tids) if level == "L2" else [], "measured_binding": binding, "sim_case": sim_case, "expected_shape": shape, "profiler_family": pfam, "profiler_recipe": prec, "profiler_builder": pbld, "implementation": impl}
def _plan_backend_kind(plan_doc: _Document, pt: _Document) -> str:
    if (bk := str(pt.get("backend_kind") or plan_doc.get("backend_kind") or "").strip().lower()):
        return bk
    sc = pt.get("sim_case") or plan_doc.get("sim_case")
    if isinstance(sc, Mapping):
        if isinstance(mdl := sc.get("model"), Mapping) and (att := str(mdl.get("attention") or "").strip().lower()):
            return att
        if sc.get("compose_model"):
            from mindie_agent.sim.export.matrix_projection import resolve_model_spec_public
            model_ref = _model_ref(sc["compose_model"])
            if isinstance(model_ref, Mapping):
                model_ref = normalize_json_object(model_ref)
            return str(resolve_model_spec_public(model_ref).attention or "").lower()
    return ""

def build_profiler_subgraph_plan(plan_doc: _Document, *, sku: str, split_tag: str = "", acquisition_id: str = "", profile_override: ResolvedSkuProfile | None = None) -> _DocumentDict:
    if str(plan_doc.get("schema") or "") == _SUBGRAPH_PLAN_SCHEMA:
        return {**dict(plan_doc), "sku": sku, **({"acquisition_id": acquisition_id} if acquisition_id else {})}
    world, plan_sha = contracts.required_ranks_for_plan(plan_doc), str(plan_doc["plan_sha256"])
    cases: list[_DocumentDict] = []
    points = (point for split in ("train_points", "heldout_points", "abi_rejection_points")
              for point in _wire_items(plan_doc.get(split) or ()) if isinstance(point, Mapping) and point.get("point_id"))
    with temporary_scaffold_profile(sku, profile_override):
        for pt in points:
            pid, topo = str(pt["point_id"]), str(pt.get("parallel_topology") or "tp1")
            pt_ranks, topo_opts = contracts.validate_parallel_topology(topo, backend_kind=_plan_backend_kind(plan_doc, pt)), parse_topo_options(topo)
            pfam, prec, pbld, impl, _sf, shape, sim_case = resolve_point_binding_and_shape(plan_doc, pt, sku=sku, profile_override=profile_override)
            level = assign_plan_point_level(plan_doc, pt)
            nodes, edges, _nb, _tids = _build_case_nodes(pid, sku=sku, pt=pt, level=level, pfam=pfam, prec=prec, pbld=pbld, impl=impl, shape=shape, topo_opts=topo_opts, sim_case=sim_case, profile_override=profile_override)
            entry_dt = _planned_dtype(shape, sim_case)
            entry: _DocumentDict = {
                "case_id": pid, "split": str(pt.get("split") or "heldout"), "level": level, "boundary": contracts.STANDARD_LEVEL_BOUNDARY_KINDS[level],
                "phase": "prefill" if _as_int(pt.get("query_tokens", 1)) > 1 else "decode", "stage": "s1_joint" if pt_ranks > 1 else "s0_local",
                "clock_operator": str(pt.get("clock_operator") or contracts.DEFAULT_CLOCK_OPERATOR), "implementation": impl, "dtype": entry_dt,
                "shape": dict(shape), "batch": _as_int(shape.get("sequences", pt.get("batch_size", 1))),
                "plan_key": {"point_id": pid, "axis": str(pt.get("axis") or "context_len"), "family": pfam, "recipe": prec, "abi": impl, "parallel_topology": topo, "level": level, "batch_size": _as_int(pt.get("batch_size", 1))},
                "nodes": nodes, "edges": edges,}
            cases.append({**entry, **({"paged": True} if pbld in {"absorbed_mla", "fused_infer_attention"} else {}),
                **({"layout": str(shape["query_layout"])} if shape.get("query_layout") else {}),
                **({"group_ranks": list(range(pt_ranks))} if world > 1 else {}), **({"parallel": topo_opts} if pt_ranks > 1 else {}),})
    return {"schema": _SUBGRAPH_PLAN_SCHEMA, "plan_id": f"{plan_sha}:{split_tag}" if split_tag else plan_sha, "plan_sha256": plan_sha, "target_id": str(plan_doc.get("target_id") or ""), "sku": sku, "stage": "s1_joint" if world > 1 else "s0_local", "world_size": world, "execution_modes": ["eager"], "cases": cases, **({"acquisition_id": acquisition_id} if acquisition_id else {})}
def _int_from(mapping: _Document, *keys: str) -> int | None:
    return next((n for key in keys if (n := _optional_wire_int(mapping.get(key))) is not None), None)
def _norm_op_key(raw: str, cid: str) -> str:
    s = str(raw or "").strip()
    return s.split(":", 1)[1].strip() if s.startswith(f"{cid}:") else s
def _primary_geometry_source(actual_shape: _Document, measured_binding: _Document | None, *, cid: str) -> _Document:
    raw_ns = actual_shape.get("node_shapes")
    if not isinstance(raw_ns, Mapping):
        return actual_shape
    norm_ns = {_norm_op_key(str(k), cid): v for k, v in raw_ns.items() if isinstance(v, Mapping)}
    if isinstance(measured_binding, Mapping):
        for nb in _wire_items(measured_binding.get("node_bindings") or ()):
            if isinstance(nb, Mapping) and str(nb.get("family") or "") in {"attention", "indexer"}:
                oid = str(nb.get("op_id") or "").strip()
                if oid in norm_ns:
                    return norm_ns[oid]
    for nval in norm_ns.values():
        if any(nval.get(mk) is not None for mk in ("heads", "kv_heads", "block_table", "top_k", "sparse_count", "paged")):
            return nval
    return actual_shape

_EXECUTED_GEOMETRY_FIELDS = {"query_tokens": ("q_len", "query_tokens", "actual_q_len", "q"),
    "context_len": ("context_len", "context", "kv_len_prior"), "kv_len": ("seq_len", "kv_len", "scanned_rows"),
    "tokens": ("tokens", "num_tokens", "m"), "sequences": ("sequences", "actual_sequences", "batch_size", "batch", "b"), "topk": ("sparse_count", "top_k", "topk"),}

def extract_shape_dims(shape: _Document, plan_key: _Document, *, plan_pt: _Document | None = None,
    expected_shape: _Document | None = None, measured_binding: _Document | None = None, cid: str = "",) -> _DocumentDict:
    """Extract canonical onboarding coordinates from executed shape without ``kv_store(seq_len=1)`` clobber."""
    dims: _DocumentDict = {}
    axis = str((plan_pt or {}).get("axis") or plan_key.get("axis") or "").strip()
    primary = _primary_geometry_source(shape, measured_binding, cid=cid or "case")
    family = (measured_binding or {}).get("family")
    needs_query_geometry = family in {"attention", "indexer"} or axis in {"context_len", "batch_x_kv_heads"}
    required_fields = {"query_tokens", "sequences"} if needs_query_geometry else set()
    if axis == "tokens":
        required_fields.add("tokens")
    for field, aliases in _EXECUTED_GEOMETRY_FIELDS.items():
        minimum = int(field != "context_len")
        reported = [primary[key] for key in aliases if key in primary]
        if reported:
            _require(all(type(value) is int and value >= minimum for value in reported), f"profiler_executed_geometry_invalid:{cid}:{field}:{reported}")
            dims[field] = reported[0]
        elif field in required_fields:
            raise ModelingError(f"profiler_executed_geometry_missing:{cid}:{field}")
    if "context_len" in dims:
        dims["context_len_source"] = "executed_context"
    elif needs_query_geometry:
        # Only unsharded KV lengths describe the same sequence as the captured query.
        topology = primary.get("parallel_topology") or shape.get("parallel_topology")
        declared = topology or (plan_pt or {}).get("parallel_topology") or plan_key.get("parallel_topology")
        _require(bool(declared), f"profiler_executed_geometry_missing:{cid}:context_len_topology")
        axes = parse_topo_options(str(declared or ""))
        _require(not (axes.get("dcp", 1) > 1 or axes.get("pcp", 1) > 1 or "kv_len" not in dims), f"profiler_executed_geometry_missing:{cid}:context_len")
        dims["context_len"] = _as_int(dims["kv_len"]) - _as_int(dims["query_tokens"])
        _require(_as_int(dims["context_len"]) >= 0, f"profiler_executed_geometry_invalid:{cid}:context_len")
        dims["context_len_source"] = "executed_kv_len_minus_query_tokens"
    if "sequences" in dims:
        dims["batch_size"] = dims["sequences"]
    if axis == "batch_x_kv_heads":
        heads = primary.get("kv_heads")
        if type(heads) is not int or heads < 1:
            raise ModelingError(f"profiler_executed_geometry_invalid:{cid}:kv_heads:{heads}")
        dims["batch_x_kv_heads"] = _as_int(dims["sequences"]) * heads
    if topology := primary.get("parallel_topology") or shape.get("parallel_topology"):
        parse_topo_options(str(topology))
        dims["parallel_topology"] = str(topology).strip().lower()
    return dims
def _assert_geo_eq(cid: str, field: str, expected: _ProfilerJson, actual: _ProfilerJson) -> None:
    if expected is not None and actual is not None and actual != expected:
        raise ModelingError(f"profiler_actual_geometry_mismatch:{cid}:{field}:expected={expected}:actual={actual}")
def _verify_gemm_actual_fields(n_act: _Document, mb: _Document, *, cid: str, oid: str) -> None:
    for dim in ("m", "n", "k"):
        _assert_geo_eq(cid, f"{dim}:{oid}", _int_from(mb, dim), _int_from(n_act, dim))
    _assert_geo_eq(cid, f"matrix_groups:{oid}", _int_from(mb, "matrix_groups") or 1, _int_from(n_act, "matrix_groups", "e"))
    exp_dt = str(mb.get("dtype") or "").strip().lower()
    exp_wdt, exp_q = str(mb.get("weight_dtype") or exp_dt).strip().lower(), str(mb.get("quant_mode") or "none").strip().lower()
    got_dt = str(n_act.get("dtype") or n_act.get("input_dtype") or "").strip().lower()
    got_wdt = str(n_act.get("weight_dtype") or "").strip().lower()
    got_q = str(n_act.get("quant_mode") or n_act.get("quantization") or "").strip().lower()
    _assert_geo_eq(cid, f"dtype:{oid}", exp_dt or None, got_dt or None)
    _assert_geo_eq(cid, f"weight_dtype:{oid}", exp_wdt or None, got_wdt or None)
    _require(got_q in {"", "none", "dense", exp_q, exp_dt}, f"profiler_actual_geometry_mismatch:{cid}:quant_mode:{oid}:expected={exp_q}:actual={got_q}")

def verify_actual_geometry_matches_plan(
    actual_shape: _Document, plan_pt: _Document, *, expected_shape: _Document, cid: str, measured_binding: _Document | None = None,) -> None:
    _require(bool(actual_shape), f"profiler_actual_shape_missing:{cid}")
    geo = _primary_geometry_source(actual_shape, measured_binding, cid=cid)
    exp_seqs = _int_from(expected_shape, "sequences")
    expected_q = _int_from(expected_shape, "q_len", "query_tokens")
    if expected_q is not None and (query := _int_from(geo, "q_len", "query_tokens", "actual_q_len")) != expected_q:
        raise ModelingError(f"profiler_actual_geometry_mismatch:{cid}:q_len:expected={expected_q}:actual={query}")
    _assert_geo_eq(cid, "sequences", exp_seqs, _int_from(geo, "sequences"))
    bt = geo.get("block_table")
    if isinstance(bt, Sequence) and not isinstance(bt, (str, bytes)) and len(bt) >= _BLOCK_TABLE_PAIR_LEN and type(bt[0]) is int:
        _assert_geo_eq(cid, "block_table_sequences", exp_seqs, int(bt[0]))
    _assert_geo_eq(cid, "seq_len", _int_from(expected_shape, "seq_len", "kv_len"), _int_from(geo, "seq_len", "kv_len"))
    if isinstance(measured_binding, Mapping):
        raw_ns = actual_shape.get("node_shapes")
        norm_ns = {_norm_op_key(str(k), cid): v for k, v in raw_ns.items() if isinstance(v, Mapping)} if isinstance(raw_ns, Mapping) else {}
        if measured_binding.get("node_bindings"):
            for nb in _wire_items(measured_binding["node_bindings"]):
                if isinstance(nb, Mapping) and str(nb.get("family") or "") in _GEMM_FAMILIES and str(nb.get("op_id") or "") in norm_ns:
                    oid = str(nb["op_id"])
                    _verify_gemm_actual_fields(norm_ns[oid], nb, cid=cid, oid=oid)
        elif str(measured_binding.get("family") or "") in _GEMM_FAMILIES:
            _verify_gemm_actual_fields(geo, measured_binding, cid=cid, oid=str(measured_binding.get("target_op_id") or "op0"))
def _quantile_ns(sorted_ns: Sequence[int], q: float) -> int:
    if not sorted_ns:
        return 0
    pos = q * (len(sorted_ns) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return int(sorted_ns[lo]) if lo == hi else int(round(sorted_ns[lo] * (1.0 - (pos - lo)) + sorted_ns[hi] * (pos - lo)))
def _sanitize_capture_shape(raw: _ProfilerJson) -> _DocumentDict:
    if not isinstance(raw, Mapping):
        return {}
    out: _DocumentDict = {}
    for k, v in raw.items():
        ks = str(k)
        if ks == "node_shapes" and isinstance(v, Mapping):
            out["node_shapes"] = {str(nk): _sanitize_capture_shape(nv) for nk, nv in v.items() if isinstance(nv, Mapping)}
        elif ks in _CAPTURE_SHAPE_KEYS:
            out[ks] = v
    return out
def _extract_row_event_ids(row: _Document) -> list[str]:
    raw = row.get("event_ids")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        cleaned = [str(ev).strip() for ev in raw if str(ev).strip()]
        if cleaned:
            return cleaned
    sample_id = str(row.get("sample_id") or "").strip()
    return [sample_id] if sample_id else []
def _resolve_attributed_event_ids(p50_row: _Document, rcpts: Sequence[_Document], group: Sequence[_Document], cid: str,) -> list[str]:
    win_rank = p50_row.get("rank")
    cands = [p50_row, *(r for r in rcpts if r.get("rank") == win_rank), *(r for r in rcpts if r.get("rank") != win_rank), *(r for r in group if r is not p50_row)]
    for rec in cands:
        if ev := _extract_row_event_ids(rec):
            return ev
    raise ModelingError(f"profiler_observation_event_ids_missing:{cid}")
def _is_qualified_observation(row: _Document) -> bool:
    if row.get("qualified") is False:
        return False
    tmode, tsrc = str(row.get("timing_mode") or "").strip().lower(), str(row.get("timer_source") or "").strip().lower()
    return tmode not in _HOST_FALLBACK_MODES and tsrc not in _HOST_FALLBACK_MODES
def _expected_ranks_for_case(plan_doc: _Document, cid: str, plan_pt: _Document | None) -> tuple[int, set[int] | None]:
    world = max(1, _as_int(plan_doc.get("world_size") or 1))
    cases = (case for case in _wire_items(plan_doc.get("cases") or ()) if isinstance(case, Mapping) and str(case.get("case_id") or "") == cid)
    for case in cases:
        canonical_key = case.get("canonical_key")
        ck: _Document = canonical_key if isinstance(canonical_key, Mapping) else {}
        grp = case.get("group_ranks") or ck.get("ordered_rank_placement") or next(
            (nd["group_ranks"] for nd in _wire_items(case.get("nodes") or ()) if isinstance(nd, Mapping) and nd.get("group_ranks")), None,)
        if isinstance(grp, Sequence) and not isinstance(grp, (str, bytes)) and grp:
            rset = {_as_int(r) for r in grp}
            return max(world, max(rset) + 1), rset
        return world, (set(range(world)) if world > 1 else None)
    topo_w = contracts.validate_parallel_topology(str(plan_pt.get("parallel_topology") or "tp1")) if plan_pt is not None else 1
    return (max(world, topo_w), set(range(topo_w))) if topo_w > 1 else (world, (set(range(world)) if world > 1 else None))
def _row_clock_and_modes(row: _Document, cid: str) -> tuple[str, str, str]:
    raw_timing, identity = str(row.get("timing_mode") or "").strip().lower(), row.get("identity")
    evidence = identity.get("execution") if isinstance(identity, Mapping) else None
    declared_graph = evidence.get("graph") if isinstance(evidence, Mapping) else None
    raw_capture = str(row.get("capture_mode") or declared_graph or "").strip().lower()
    try:
        timing = _TIMING_MODE_ALIASES.get(raw_timing) or TimingMode(raw_timing)
    except ValueError as exc:
        raise ModelingError(f"profiler_timing_mode_invalid:{cid}:{raw_timing!r}") from exc
    try:
        capture = CaptureMode(raw_capture)
    except ValueError as exc:
        raise ModelingError(f"profiler_capture_mode_invalid:{cid}:{raw_capture!r}") from exc
    clock = str(row.get("clock_operator") or _TIMING_CLOCKS[timing]).strip()
    _require(clock in contracts.VALID_CLOCK_OPERATORS, f"profiler_clock_operator_invalid:{cid}:{clock!r}")
    return timing.value, capture.value, clock
def _extract_acquisition_stack_revision(sources: Sequence[_Document], cid: str) -> tuple[str, str]:
    va_revs: list[str] = []
    cann_vers: list[str] = []
    for src in (s for s in sources if isinstance(s, Mapping)):
        stack_fields = src.get("stack")
        st: _Document = stack_fields if isinstance(stack_fields, Mapping) else {}
        package = st.get(contracts.OBSERVATION_STACK_PACKAGE)
        stack: _Document = package if isinstance(package, Mapping) else {}
        va_revs.extend(v for v in (str(src.get(contracts.OBSERVATION_REVISION_FIELD) or "").strip().lower(), str(stack.get("revision") or "").strip().lower()) if v)
        cann_vers.extend(v for v in (str(src.get("cann_toolkit") or src.get("cann_toolkit_revision") or "").strip(), str(st.get("cann_toolkit") or st.get("cann_toolkit_revision") or "").strip()) if v)
    if va_revs and any(r != va_revs[0] and not (va_revs[0].startswith(r) or r.startswith(va_revs[0])) for r in va_revs[1:]):
        raise ModelingError(f"profiler_observation_conflicting_revisions:{cid}:{va_revs[0][:8]}")
    if len(set(cann_vers)) > 1:
        raise ModelingError(f"profiler_observation_conflicting_cann_toolkit:{cid}:{sorted(set(cann_vers))}")
    return (va_revs[0] if va_revs else ""), (cann_vers[0] if cann_vers else "")
def _abi_rejection_row(raw: _Document, cid: str, reason: str) -> _DocumentDict:
    return {"point_id": cid, "rejected": True, "abi_error": reason, "executed_shape": _copy_document(raw.get("executed_shape") or raw.get("actual_shape") or {})}

_PROFILER_CAPTURE_SCHEMAS = frozenset({_OBSERVATION_SCHEMA, _OBSERVATION_V2_SCHEMA, _RECEIPT_SCHEMA, _SUBGRAPH_RUN_SCHEMA,})

def _capture_rows(document: _ProfilerJson) -> Sequence[_Document]:
    if isinstance(document, Mapping):
        schema = document.get("schema")
        if schema == "mindie-multilevel-manifest/1" and "cases" in document:
            document = document["cases"]
        elif schema == _SUBGRAPH_RUN_SCHEMA and "records" in document:
            document = document["records"]
        else:
            raise ModelingError(f"onboarding_capture_schema_unknown:{schema}")
    if not _is_capture_array(document):
        raise ModelingError("onboarding_capture_rows_required")
    if not _contains_capture_rows(document):
        raise ModelingError("onboarding_capture_row_must_be_mapping")
    return document
def _is_capture_array(value: _ProfilerJson) -> typing.TypeGuard[Sequence[_ProfilerJson]]:
    return isinstance(value, (list, tuple))
def _contains_capture_rows(value: Sequence[_ProfilerJson]) -> typing.TypeGuard[Sequence[_Document]]:
    return all(isinstance(row, Mapping) for row in value)
def _bind_capture_point(row: _Document, *, cid: str, sku: str, split: _ProfilerJson, plan_sha: str, is_receipt: bool,) -> None:
    _require(not (row.get("point_id", cid) != cid or row.get("case_id", cid) != cid), f"onboarding_capture_point_id_conflict:{cid}")
    source_plans = {row[key] for key in ("plan_sha256", "plan_id") if row.get(key)}
    _require(not (source_plans != {plan_sha} and (source_plans or not is_receipt)), f"onboarding_capture_plan_digest_mismatch:{cid}")
    if row.get("split") != split:
        raise ModelingError(f"onboarding_capture_split_mismatch:{cid}:expected={split}:got={row.get('split')}")
    capture_sku = row.get("sku")
    if capture_sku != sku and (not is_receipt or capture_sku is not None):
        raise ModelingError(f"onboarding_capture_sku_mismatch:{cid}:expected={sku}:got={capture_sku}")
def _verify_sealed_capture(row: _Document, cid: str) -> _Document:
    capture = row.get("capture")
    if not isinstance(capture, Mapping) or capture.get("schema") != contracts.ONBOARDING_CAPTURE_SCHEMA:
        raise ModelingError(f"onboarding_capture_seal_missing:{cid}")
    _require(contracts.sha256_bytes(contracts.canonical_json_bytes(capture)) == row.get("raw_sha256"), f"onboarding_capture_digest_mismatch:{cid}")
    _require(not any(row.get(key) != value for key, value in capture.items()), f"onboarding_capture_evidence_mismatch:{cid}")
    source_sha = capture.get("source_sha256", "")
    if not isinstance(source_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha):
        raise ModelingError(f"onboarding_capture_source_digest_invalid:{cid}")
    return capture
def _project_capture(evidence: _Document, *, plan_pt: _Document, binding: _PointBinding, raw_sha: str,) -> _DocumentDict:
    cid, split, clock = str(evidence["point_id"]), evidence["split"], evidence["clock_operator"]
    dims = extract_shape_dims(_require_document(evidence["actual_shape"]), plan_pt, plan_pt=plan_pt, expected_shape=binding["expected_shape"],
        measured_binding=binding["measured_binding"], cid=cid,)
    return {**evidence, **dims, "capture": dict(evidence), "status": "ok", "raw_sha256": raw_sha,
        "capture_uri": contracts.sanitize_public_capture_uri("", raw_sha256=raw_sha, default_prefix=f"capture://{split}"),
        "busy_union_ns": evidence["measured_ns"] if clock == "busy_union" else None, "elapsed_span_ns": evidence["measured_ns"] if clock == "elapsed_span" else None,
        "sim_case": binding["sim_case"], "phase": binding["phase"], "target_family": binding["target_family"], "target_op_id": binding["target_op_id"],
        "target_op_ids": binding["target_op_ids"], "measured_binding": binding["measured_binding"], "implementation": binding["implementation"],}
def _verify_capture_geometry(shape: _ProfilerJson, point: _Document, binding: _PointBinding, *, strict: bool,) -> None:
    cid = str(point["point_id"])
    if not isinstance(shape, Mapping):
        _require(bool(shape), f"profiler_actual_shape_missing:{cid}")
        shape = _require_document(shape)
    expected, measured = binding["expected_shape"], binding["measured_binding"]
    verify_actual_geometry_matches_plan(shape, point, expected_shape=expected, cid=cid, measured_binding=measured)
    if strict:
        geo = _primary_geometry_source(shape, measured, cid=cid)
        dtype = geo.get("dtype") or geo.get("query_dtype") or geo.get("input_dtype")
        expected_dtype = _planned_dtype(expected, binding["sim_case"])
        _require(dtype == expected_dtype, f"profiler_actual_geometry_mismatch:{cid}:dtype:expected={expected_dtype}:actual={dtype}")

_RankSample: typing.TypeAlias = tuple[int, int, _Document]

def _sample_order(item: _RankSample) -> tuple[int, int]:
    return item[0], item[1]
def _digest_sort_key(value: _ProfilerJson) -> str | int | float | tuple[_ProfilerJson, ...]:
    if isinstance(value, (str, int, float, tuple)):
        return value
    raise TypeError(f"unorderable environment fingerprint of type '{type(value).__name__}'")

def normalize_profiler_records(raw_records: Sequence[_ProfilerJson], *, plan_doc: _Document, sku: str, endpoint_alias: str = "",
    capture_out_dir: str | Path | None = None, profile_override: ResolvedSkuProfile | None = None, ) -> tuple[list[_DocumentDict], list[_DocumentDict]]:
    """Bind device observations to plan points before sealing capture evidence."""
    strict = plan_doc.get("family") != "sku_suite"
    plan_sha = contracts.verify_cliff_plan_integrity(plan_doc)
    if plan_doc["sku"] != sku:
        raise ModelingError(f"cliff_plan_sku_mismatch:expected={sku}:plan={plan_doc['sku']}")
    plan_pts = {point["point_id"]: point for split in ("train_points", "heldout_points")
        for item in _wire_items(plan_doc[split]) for point in (_require_document(item),)}
    abi_points = {_require_document(item)["point_id"] for item in _wire_items(plan_doc["abi_rejection_points"])}
    sealed_rows: list[_DocumentDict] = []
    raw_by_case: dict[tuple[str, str, str], list[_Document]] = {}
    receipts: dict[tuple[str, str, str], list[_Document]] = {}
    abi_rows: list[_DocumentDict] = []
    for raw_record in raw_records:
        rec = _require_document(raw_record)
        cid, schema = str(rec.get("case_id") or rec.get("point_id") or "").strip(), rec.get("schema")
        status, rtype = str(rec.get("status", "ok")).strip().lower(), rec.get("record_type")
        is_receipt = rtype == "receipt" or schema in {_RECEIPT_SCHEMA, _SUBGRAPH_RUN_SCHEMA}
        if schema not in _PROFILER_CAPTURE_SCHEMAS | {contracts.ONBOARDING_CAPTURE_SCHEMA}:
            if schema is not None or strict:
                raise ModelingError(f"onboarding_capture_schema_unknown:{cid}:{schema}")
            # The SKU multilevel manifest declares the gate-case shape at the file boundary.
            if status not in _ABI_REJECT_STATUSES:
                sealed_rows.append(dict(rec))
                continue
        reject = status in _ABI_REJECT_STATUSES
        if reject and cid in abi_points:
            if strict:
                _bind_capture_point(rec, cid=cid, sku=sku, split="abi_rejection", plan_sha=plan_sha, is_receipt=is_receipt)
            abi_rows.append(_abi_rejection_row(rec, cid, str(rec.get("reason") or rec.get("abi_error") or "")))
            continue
        _require(cid in plan_pts, f"onboarding_capture_point_unknown:{cid}")
        split = str(rec.get("split") or plan_pts[cid]["split"]).strip().lower()
        if strict:
            _bind_capture_point(rec, cid=cid, sku=sku, split=plan_pts[cid]["split"], plan_sha=plan_sha, is_receipt=is_receipt)
        if schema == contracts.ONBOARDING_CAPTURE_SCHEMA:
            capture = _verify_sealed_capture(rec, cid)
            binding = resolve_point_measured_binding(plan_doc, plan_pts[cid], sku=sku, profile_override=profile_override)
            _verify_capture_geometry(capture["actual_shape"], plan_pts[cid], binding, strict=strict)
            sealed_rows.append(_project_capture(capture, plan_pt=plan_pts[cid], binding=binding, raw_sha=str(rec["raw_sha256"])))
            continue
        acq_k = str(rec.get("acquisition_id") or rec.get("acquisition_root") or rec.get("acquisition_uid") or "")
        if is_receipt:
            receipts.setdefault((cid, split, acq_k), []).append(rec)
        elif rtype == "observation":
            _require(status in {"", "ok", "passed", "pass"}, f"profiler_observation_status_invalid:{cid}:status={status}")
            raw_by_case.setdefault((cid, split, acq_k), []).append(rec)
    buckets: dict[tuple[str, str, str, str, str, str], list[_Document]] = {}
    for (cid, split, acq_k), raw_group in sorted(raw_by_case.items()):
        qual_group = [r for r in raw_group if _is_qualified_observation(r)]
        _require(bool(qual_group), f"profiler_observation_unqualified:{cid}")
        for r in qual_group:
            tmode, cap, ck = _row_clock_and_modes(r, cid)
            buckets.setdefault((cid, split, acq_k, tmode, cap, ck), []).append(r)
    clean_ep = contracts.sanitize_public_alias(endpoint_alias or sku, sku)
    out_rows = list(sealed_rows)
    for (cid, split, acq_k, _tmode, _cap, clock_op), group in sorted(buckets.items()):
        plan_pt = plan_pts[cid]
        binfo = resolve_point_measured_binding(plan_doc, plan_pt, sku=sku, profile_override=profile_override)
        rcpts = receipts.get((cid, split, acq_k)) or []
        if not rcpts and acq_k and (unkeyed := receipts.get((cid, split, ""))):
            obs_rids = {_TRIAL_SUFFIX_RE.sub("", str(g.get("run_id") or "").strip()) for g in group}
            rcpts = [r for r in unkeyed if not (rr := _TRIAL_SUFFIX_RE.sub("", str(r.get("run_id") or "").strip())) or any(o == rr or o.startswith(f"{rr}.") for o in obs_rids)]
        actual_shape: _DocumentDict = {}
        for src in (*rcpts, *group):
            cand = src.get("actual_executed_shape") or src.get("actual_shape") or src.get("executed_shape")
            if isinstance(cand, Mapping) and cand:
                actual_shape = dict(cand)
            node_shapes = src.get("node_shapes")
            if isinstance(node_shapes, Mapping) and node_shapes:
                actual_shape["node_shapes"] = dict(node_shapes)
            if actual_shape:
                break
        _verify_capture_geometry(actual_shape, plan_pt, binfo, strict=strict)
        if strict:
            for row in group:
                row_shape = row.get("actual_executed_shape") or row.get("actual_shape")
                if row_shape:
                    if not isinstance(row_shape, Mapping):
                        raise TypeError(f"'{type(row_shape).__name__}' object is not a mapping")
                    _verify_capture_geometry({**actual_shape, **row_shape}, plan_pt, binfo, strict=True)
        exp_world, exp_ranks = _expected_ranks_for_case(plan_doc, cid, plan_pt)
        by_slot: dict[int | tuple[_ProfilerJson, _ProfilerJson], list[_RankSample]] = {}
        ranks_seen: set[int] = set()
        for idx_g, row in enumerate(group):
            ms = row.get("duration_ms")
            raw_duration = row.get("duration_us") if ms is None else ms
            duration_key = "duration_us" if ms is None else "duration_ms"
            duration_us = observation_duration_us({duration_key: raw_duration} if isinstance(raw_duration, (int, float)) else {},)
            if duration_us is None:
                raise ModelingError(f"profiler_sample_duration_invalid:{cid}")
            raw_rank = row.get("rank")
            _require(raw_rank is not None and not isinstance(raw_rank, bool), f"profiler_observation_rank_missing:{cid}")
            try:
                rank_int = _as_int(raw_rank)
            except (TypeError, ValueError) as exc:
                raise ModelingError(f"profiler_observation_rank_invalid:{cid}:rank={raw_rank!r}") from exc
            if rank_int < 0 or (exp_ranks is not None and rank_int not in exp_ranks) or (exp_world > 1 and rank_int >= exp_world):
                raise ModelingError(f"profiler_observation_rank_invalid:{cid}:rank={raw_rank!r}")
            ranks_seen.add(rank_int)
            slot_key: int | tuple[_ProfilerJson, _ProfilerJson] = (
                (row.get("trial"), row.get("repeat_index")) if ("trial" in row or "repeat_index" in row) else idx_g
            )
            by_slot.setdefault(slot_key, []).append((round(duration_us * (contracts.NS_PER_MS / 1000)), rank_int, row))
        if exp_ranks is not None:
            for entries in by_slot.values():
                got_r = {item[1] for item in entries}
                if got_r != exp_ranks:
                    raise ModelingError(f"profiler_observation_rank_set_incomplete:{cid}:expected={sorted(exp_ranks)}:got={sorted(got_r)}")
        slot_peaks = sorted((max(entries, key=_sample_order) for entries in by_slot.values()), key=_sample_order)
        durs_ns = [item[0] for item in slot_peaks]
        p50_ns, p99_ns = _quantile_ns(durs_ns, _P50_Q), _quantile_ns(durs_ns, _P99_Q)
        def distance_from_p50(item: _RankSample, median: int = p50_ns) -> int:
            return abs(item[0] - median)

        p50_row, first = min(slot_peaks, key=distance_from_p50)[2], group[0]
        event_ids = _resolve_attributed_event_ids(p50_row, rcpts, group, cid)
        level = binfo["level"]
        explicit_acq = acq_k or str(first.get("acquisition_id") or first.get("acquisition_root") or ((rcpts[0].get("acquisition_id") or rcpts[0].get("acquisition_root")) if rcpts else "") or "").strip()
        base_acq = str((plan_doc.get("train_lineage_root") if split == "train" else plan_doc.get("heldout_lineage_root")) or f"acq-{split}")
        acq_id = explicit_acq or (f"{base_acq}-{level.lower()}" if split == "heldout" else base_acq)
        base_rid = _TRIAL_SUFFIX_RE.sub("", str(first.get("run_id") or f"run-{cid}"))
        pub_rid = contracts.sanitize_public_run_id(base_rid)
        timed_nodes = list(next((value for row in (*rcpts, *group)
             if isinstance(value := row.get("timed_nodes"), Sequence) and not isinstance(value, (str, bytes)) and value), (),))
        clean_shape = _sanitize_capture_shape(actual_shape)
        acq_va_rev, acq_cann_ver = _extract_acquisition_stack_revision((*rcpts, *group, plan_doc), cid)
        source_rows: list[_Document] = [*rcpts, *group]
        source_sha = contracts.sha256_bytes(contracts.canonical_json_bytes(source_rows))
        env_digests = {row["env_fingerprint_id"] for row in group if row.get("env_fingerprint_id")}
        if strict and (len(env_digests) > 1 or not (env_digests or (acq_va_rev and acq_cann_ver))):
            raise ModelingError(f"onboarding_capture_environment_unverified:{cid}")
        evidence: _DocumentDict = {"schema": contracts.ONBOARDING_CAPTURE_SCHEMA, "endpoint_alias": clean_ep, "case_id": cid, "point_id": cid,
            "plan_sha256": plan_sha, "source_sha256": source_sha, "sku": sku, "split": split, "level": level, "acquisition_root": acq_id,
            "run_uid": pub_rid, "clock_operator": clock_op, "timing_mode": _tmode, "capture_mode": _cap, "measured_ns": p50_ns,
            "measured_p99_ns": p99_ns, "device_ranks": sorted(ranks_seen), "event_ids": event_ids, "actual_shape": clean_shape,
            "timed_nodes": timed_nodes, "environment_digests": sorted(env_digests, key=_digest_sort_key),
            contracts.OBSERVATION_REVISION_FIELD: acq_va_rev, "cann_toolkit": acq_cann_ver,}
        cap_bytes = contracts.canonical_json_bytes(evidence)
        raw_sha = contracts.sha256_bytes(cap_bytes)
        if capture_out_dir is not None:
            contracts.write_atomic_bytes(Path(capture_out_dir) / f"{raw_sha}.json", cap_bytes)
        out_rows.append(_project_capture(evidence, plan_pt=plan_pt, binding=binfo, raw_sha=raw_sha))
    contracts.assert_sanitized_payload(out_rows, field_name="profiler_normalized_rows")
    return out_rows, abi_rows
_ProfilerRunner: typing.TypeAlias = Callable[[_Document], Iterable[_Document]]
_LeaseAcquirer: typing.TypeAlias = Callable[[str, int], AbstractContextManager[Mapping[str, acquisition._LeaseValue]]]
_ProfilerRankLauncher = Callable[[tuple[tuple[str, ...], ...], Mapping[str, str], Path, int], None]
_profiler_rank_launcher: ContextVar[_ProfilerRankLauncher | None] = ContextVar("profiler_rank_launcher", default=None)

@contextmanager
def use_profiler_rank_launcher(launcher: _ProfilerRankLauncher) -> Iterator[None]:
    token = _profiler_rank_launcher.set(launcher)
    try:
        yield
    finally:
        _profiler_rank_launcher.reset(token)
def _rank_wire_value(value: _ProfilerJson) -> BenchJson:
    match value:
        case int() | float() | str() | bytes():
            return value
        case Mapping():
            return {key: _rank_wire_value(item) for key, item in value.items() if item is not None}
        case Sequence():
            return tuple(map(_rank_wire_value, value))
    return JsonNull.NULL
def _required_ranks(plan_doc: _Document) -> int:
    # Rank discovery treats None-valued fields as absent. Keep the original
    # document intact for hashing and for the subprocess plan.
    declared = contracts.required_ranks_for_plan(plan_doc)
    placement = {key: _rank_wire_value(value) for key in ("world_size", "cases") if (value := plan_doc.get(key)) is not None}
    return acquisition.plan_required_ranks(placement, declared)

def run_profiler_bench_subprocess(plan_doc: _Document, *, sku: str, profiler_root: str | Path | None = None,
    endpoint_alias: str = "", allowed_phy_ids: Sequence[int] = (), fence_token: int | None = None,
    timeout_s: int = contracts.DEFAULT_GATE_SUBPROCESS_TIMEOUT_S, capture_out_dir: str | Path | None = None,
    profile_override: ResolvedSkuProfile | None = None, campaign_dir: str | Path | None = None,) -> tuple[list[_DocumentDict], list[_DocumentDict]]:
    """Execute coordinated ``mindie_profiler bench`` (concurrent S1 ranks; zero pipe/rank deadlock)."""
    launch = _profiler_rank_launcher.get()
    if launch is None:
        raise ModelingError("live_profiler_requires_product_cli_or_custom_runner")
    is_v2 = str(plan_doc.get("schema") or "") == _BENCH_PLAN_V2_SCHEMA
    sg_plan = dict(plan_doc) if is_v2 else build_profiler_subgraph_plan(plan_doc, sku=sku, profile_override=profile_override)
    world = _required_ranks(sg_plan)
    env = dict(os.environ)
    if profiler_root is not None:
        env["PYTHONPATH"] = str(Path(profiler_root).resolve()) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if allowed_phy_ids:
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(int(d)) for d in allowed_phy_ids)
    if fence_token is not None:
        env["MINDIE_LEASE_FENCE_TOKEN"] = str(int(fence_token))
    commands: tuple[tuple[str, ...], ...]
    with tempfile.TemporaryDirectory(prefix="msim-prof-") as tmp_dir:
        tmp = Path(tmp_dir)
        plan_f, obs_f, out_f = contracts.write_atomic_json(tmp / "plan.json", sg_plan), tmp / "obs.jsonl", tmp / "out.json"
        cdir = (Path(campaign_dir) if campaign_dir is not None else (tmp / "campaign")) if (is_v2 or campaign_dir is not None) else None
        if cdir is not None:
            cdir.mkdir(parents=True, exist_ok=True)
            command = ("bench", "run-plan", "--plan", str(plan_f), "--world-size", str(world), "--campaign-dir", str(cdir), "--out", str(out_f))
            commands = (command,) * world
        else:
            commands = tuple(("bench", "subgraph", "--plan", str(plan_f), "--observations",
                 str(tmp / f"obs.rank{rank}.jsonl" if world > 1 else obs_f), "--out", str(out_f)) for rank in range(world))
        launch(commands, env, tmp, timeout_s)
        raw = _collect_rank_outputs(tmp, out_f, obs_f, world, cdir=cdir)
    return normalize_profiler_records(raw, plan_doc=plan_doc, sku=sku, endpoint_alias=endpoint_alias,
                                      capture_out_dir=capture_out_dir, profile_override=profile_override)

def acquire_stage3_observations(plan_doc: _Document, *, sku: str, raw_source: str | Path | Sequence[_Document] | None = None,
    custom_runner: _ProfilerRunner | None = None, live_profiler: bool = False, endpoint_alias: str = "",
    profiler_root: str | Path | None = None, coordinator_bin: str = "", capture_root: str | Path | None = None,
    profile_override: ResolvedSkuProfile | None = None, abi_rejection_results: Sequence[_Document] | None = None,
    lease_acquirer: _LeaseAcquirer | None = None,) -> tuple[list[_DocumentDict], list[_DocumentDict], _DocumentDict, int]:
    """Acquire and normalize Stage-3 silicon rows via custom runner, live profiler + HostQueue, or offline replay."""
    req_npus = _required_ranks(plan_doc)
    lease_pub: _DocumentDict = {}
    rows: list[_DocumentDict] = []
    abi_obs = [dict(r) for r in (abi_rejection_results or ()) if isinstance(r, Mapping)]
    if live_profiler and custom_runner is None:
        min_ttl = contracts.DEFAULT_GATE_SUBPROCESS_TIMEOUT_S + contracts.DEFAULT_CLEANUP_GRACE_S
        lctx = lease_acquirer(sku, min_ttl) if lease_acquirer else acquisition.acquire_coordinator_host_queue_lease(endpoint_alias, npu_count=req_npus, ttl_seconds=min_ttl, min_subprocess_timeout_s=contracts.DEFAULT_GATE_SUBPROCESS_TIMEOUT_S, coordinator_bin=coordinator_bin)
        with lctx as linfo:
            _, fence, devs, _ = acquisition.validate_host_queue_grant(linfo, required_devices=req_npus, min_ttl_seconds=min_ttl)
            rows, norm_abi = run_profiler_bench_subprocess(plan_doc, sku=sku, profiler_root=profiler_root, endpoint_alias=endpoint_alias, allowed_phy_ids=devs, fence_token=fence, capture_out_dir=capture_root, profile_override=profile_override)
            abi_obs = abi_obs or norm_abi
        sanitized_lease: _DocumentDict = contracts.sanitize_lease_for_receipt(linfo)
        lease_pub = sanitized_lease
    elif custom_runner is not None or raw_source is not None:
        raw_list: Sequence[_Document]
        if custom_runner is not None:
            raw_list = list(custom_runner(plan_doc))
        else:
            if isinstance(raw_source, Sequence) and not isinstance(raw_source, str):
                raw_list = _capture_rows(raw_source)
            elif raw_source is not None:
                raw_list = _capture_rows(contracts.read_bounded_json(raw_source))
            else:
                raise ModelingError("profiler_raw_source_required")
        rows, norm_abi = normalize_profiler_records(raw_list, plan_doc=plan_doc, sku=sku, endpoint_alias=endpoint_alias,
            capture_out_dir=capture_root, profile_override=profile_override,)
        abi_obs = abi_obs or norm_abi
    return rows, abi_obs, lease_pub, req_npus

def resolve_profiler_builder_strict(family: str, recipe: str, impl: str, *, dtypes: Sequence[str] = (), meta: _Document | None = None, profiler_root: str | Path | None = None) -> tuple[str, str]:
    try:
        builder, abi = matrix_projection.resolve_builder_strict(family, recipe, impl, tuple(dtypes), meta or {})
    except UnmodeledCapabilityError as exc:
        raise ModelingError(f"profiler_builder_unmodeled:{exc}") from exc
    if profiler_root is not None:
        from ...contracts.wire import read_bench_builders
        path = Path(profiler_root).resolve()
        if path.is_dir() and path != Path(__file__).resolve().parents[3]:
            path = path / "bench-builders.json"
        if path.is_file():
            registry = read_bench_builders(path.read_bytes())
            _require(builder in registry.builder_ids, f"profiler_builder_unmodeled:{builder}")
        elif path != Path(__file__).resolve().parents[3]:
            raise ModelingError("profiler_owner_unavailable:missing:bench-builders.json")
    return builder, abi
