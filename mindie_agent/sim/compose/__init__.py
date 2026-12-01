# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic Case synthesizer for catalog, preset, and custom models.

[Role]
  Resolve hardware SKU aliases and synthesize complete, closed-world simulation
  ``Case`` dictionaries from catalog models, local config paths, or inline
  mappings alongside explicit parallelism, workload, runtime, and SLO inputs.

[Invariants]
  * Hardware SKUs resolve against registered Ascend and custom profiles;
    topology aliases only add an explicit multi-tier preset.
  * Parallelism dimensions, structural overrides, and orthogonal compilation
    flags (``graph_capture_mode`` vs ``enable_torch_compile``/``enable_npugraph_ex``)
    are validated explicitly without silent fallback.
  * Every synthesized dictionary is verified via ``parse_case`` before return.

[Timeouts & Locks]
  Bounded local JSON config reads (< 50 MiB); no network, NPU, subprocess, or
  file locks.

[Side-Effect Policy]
  Pure in-memory case synthesis; no filesystem writes.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
    default_ranks_per_node,
)
from mindie_agent.sim.backends.ascend import (
    materialize as materialize_ascend,
)
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.compose.inputs import (
    DEFAULT_CONTEXT_TOKENS_FOR_QUANT,
    DERIVED_ASCEND_SKUS,
    HARDWARE_ALIASES,
    HARDWARE_TOPOLOGY_ALIASES,
    _apply_quant_override,
    _apply_structural_overrides,
    _arch_key,
    _ensure_registered_profiles,
    _resolve_hardware,
    _resolve_max_position_embeddings,
    _resolve_model_spec,
    _tier4_router_spec,
    _to_jsonable,
    curated_quant_compatible_with_profile,
    default_work_unit_for_domain,
    ensure_native_mla_draft,
    infer_workload_domain,
    prepare_speculation,
    resolve_checkpoint_quant_map,
    resolve_hardware_sku,
    synthetic_checkpoint_quant_map,
)
from mindie_agent.sim.compose.runtime import (
    PIECEWISE_CAPTURE_BASE_KEYS,
    _bind_case_contracts,
    _resolve_stack_plans,
    _supports_sequence_parallel,
    apply_arch_weight_nz_policy,
    bind_sku_host_dma_rates,
    capture_keys,
    filter_fp4_norm_quant_domain,
    finalize_compilation_spine,
    needs_activation_quantization,
    register_composed_contracts,
    resolve_case_contracts,
    resolve_moe_route_policy,
    snapshot_kernel_keys,
    stamp_stack_profile_origins,
    summarize_single_spine_metadata,
    sync_case_lowerings_from_plan,
    sync_moe_route_on_runtime,
    va_recommended_config,
)
from mindie_agent.sim.schema.common import ModelingError, validate_expert_partition
from mindie_agent.sim.schema.hardware import Hardware as Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import (
    ParallelSpec,
    right_padded_sequence_parallel,
    validate_right_padded_sequence_parallel,
)
from mindie_agent.sim.schema.scenario import validate_deployment_mode
from mindie_agent.sim.schema.stack import STACK_TRACKS, StackTrack
from mindie_agent.sim.stacks.registry import resolve_stack_for_scenario
from mindie_agent.sim.stacks.vllm_ascend.adapter import _mla_preprocess_mode
from mindie_agent.sim.stacks.vllm_ascend.profiles import (
    FUSED_MC2_MEGAMOE_SHARED,
    shipping_collective_policy,
    simulation_config,
)
from mindie_agent.sim.stacks.vllm_ascend.speculative import ZERO_NEURAL_DRAFT_METHODS

BYTES_PER_GB = 1_000_000_000.0
DEFAULT_RANKS_PER_NODE = 8
DEFAULT_MAX_MODEL_LEN = 32768
MIN_DEFAULT_MAX_SEQS = 16
PD_DECODE_DEFAULT_MAX_SEQS = 256
MIN_DEFAULT_MAX_BATCHED_TOKENS = 8192
PD_DECODE_MIN_BATCHED_TOKENS = 768
DEFAULT_PARALLEL = 1
DEFAULT_PREFIX_TOKENS = 0
DEFAULT_CONCURRENCY = 1
DEFAULT_BLOCK_SIZE = 128
DEFAULT_ARRIVAL_GAP_MS = 0.0
DEFAULT_MTP_TOKENS = 0
DEFAULT_MTP_ACCEPT = 1.0
DEFAULT_LOCAL_WIDTH = 1
DEFAULT_REDUNDANT_EXPERTS = 0
DEFAULT_SPECULATIVE_ACCEPT_RATE = 0.70
_PARALLEL_AXES = ("tp", "dp", "ep", "pp", "pcp", "dcp")
_VALID_DEPLOYMENT_ROLES = frozenset({"colocated", "pd_prefill", "pd_decode"})
_CACHE_DTYPE_ALIASES = {"fp8": "fp8_e4m3", "c8": "int8"}
_TOPOLOGY_PRESET_ARCH_PREFIXES = {"a2": "a2_", "a3": "a3_", "a5": "a5_"}


def _resolve_machine_topology_preset(
    sku: str,
    backend: str,
    alias_preset: str,
    hw_raw: Mapping[str, Any],
    topology_preset: str | None,
    superpod_size: int | None,
) -> str:
    preset = str(topology_preset or alias_preset or hw_raw.get("topology_preset") or "")
    if preset and backend != "ascend":
        raise ModelingError(f"hardware_topology_preset_unsupported:{backend}:{preset}")
    if preset and preset not in ASCEND_TOPOLOGY_PRESETS:
        raise ModelingError(f"ascend_topology_preset_unknown:{preset}")
    arch = _arch_key(sku) if backend == "ascend" else ""
    if preset and arch in _TOPOLOGY_PRESET_ARCH_PREFIXES:
        expected_prefix = _TOPOLOGY_PRESET_ARCH_PREFIXES[arch]
        if not preset.startswith(expected_prefix):
            raise ModelingError(f"ascend_topology_preset_incompatible:{sku}:{preset}")
    resolved_superpod = superpod_size if superpod_size is not None else hw_raw.get("superpod_size")
    if arch == "a2" and resolved_superpod is not None:
        raise ModelingError(f"a2_superpod_unsupported:{sku}:superpod_size={resolved_superpod}")
    return preset


def _materialize_machine(
    hardware: str | Mapping[str, Any], *, required_devices: int,
    num_devices: int | None, ranks_per_node: int | None,
    topology_preset: str | None, inter_node_bw_gbps: float | None,
    intra_node_bw_gbps: float | None, intra_package_bw_gbps: float | None,
    inter_node_bw_util: float | None, intra_node_bw_util: float | None,
    intra_package_bw_util: float | None, inter_node_latency_us: float | None,
    intra_node_latency_us: float | None, intra_package_latency_us: float | None,
    superpod_size: int | None, superpod_bw_gbps: float | None,
    inter_pod_bw_gbps: float | None, intra_bw_4p_gbps: float | None,
    intra_bw_8p_gbps: float | None,
) -> tuple[str, str, dict[str, Any]]:
    """[Cohesive-Pipeline] Resolve the hardware preset, network, and physical topology."""
    hw_raw = dict(hardware) if isinstance(hardware, Mapping) else {}
    sku, backend, alias_preset = _resolve_hardware(hardware)
    preset = _resolve_machine_topology_preset(
        sku, backend, alias_preset, hw_raw, topology_preset, superpod_size,
    )
    preset_defaults = ASCEND_TOPOLOGY_PRESETS.get(preset, {})
    resolved_devices = int(
        num_devices if num_devices is not None else hw_raw.get("num_devices", required_devices)
    )
    if resolved_devices < required_devices:
        raise ModelingError(f"insufficient_num_devices:{resolved_devices}:required:{required_devices}")
    prof_rpn = None
    if backend == "ascend":
        prof_entry = _ensure_registered_profiles().get(sku)
        if isinstance(prof_entry, Mapping):
            prof_rpn = prof_entry.get("physical_ranks_per_node") or prof_entry.get("ranks_per_node")
    base_rpn = (int(prof_rpn) if prof_rpn else default_ranks_per_node(sku)) if backend == "ascend" else DEFAULT_RANKS_PER_NODE
    phys_rpn = int(preset_defaults.get("ranks_per_node", base_rpn))
    default_rpn = min(resolved_devices, base_rpn)
    if preset_defaults:
        default_rpn = int(preset_defaults.get("ranks_per_node", default_rpn))
    resolved_rpn = int(
        ranks_per_node if ranks_per_node is not None else hw_raw.get("ranks_per_node", default_rpn)
    )
    phys_rpn = max(phys_rpn, resolved_rpn)
    network: dict[str, Any] = {}
    for kind, value in (
        ("inter_node", inter_node_bw_gbps),
        ("intra_node", intra_node_bw_gbps),
        ("intra_package", intra_package_bw_gbps),
    ):
        if value is not None:
            network[f"{kind}_bw_bytes_per_s"] = float(value) * BYTES_PER_GB
    for name, value in (
        ("inter_node_bw_util", inter_node_bw_util), ("intra_node_bw_util", intra_node_bw_util),
        ("intra_package_bw_util", intra_package_bw_util), ("inter_node_latency_us", inter_node_latency_us),
        ("intra_node_latency_us", intra_node_latency_us), ("intra_package_latency_us", intra_package_latency_us),
        ("superpod_size", superpod_size), ("superpod_bw_gbps", superpod_bw_gbps),
        ("inter_pod_bw_gbps", inter_pod_bw_gbps), ("intra_bw_4p_gbps", intra_bw_4p_gbps),
        ("intra_bw_8p_gbps", intra_bw_8p_gbps),
    ):
        if value is not None:
            network[name] = value
    machine_input = {
        **hw_raw, **network, "sku": sku,
        "num_devices": resolved_devices,
        "ranks_per_node": resolved_rpn,
        "physical_ranks_per_node": phys_rpn,
        "ranks_per_node_explicit": (
            True if ranks_per_node is not None
            else bool(hw_raw.get("ranks_per_node_explicit", "ranks_per_node" in hw_raw))
        ),
    }
    if preset:
        machine_input["topology_preset"] = preset
    if "device" in machine_input and "links" in machine_input:
        from mindie_agent.sim.schema.hardware_links import Link, apply_network_overrides
        parsed_links = tuple(
            Link.from_mapping(link, default_members=range(resolved_devices))
            for link in machine_input["links"]
        )
        parsed_links = apply_network_overrides(parsed_links, network)
        machine = {**machine_input, "links": [link.to_dict() for link in parsed_links]}
    elif backend == "custom":
        from mindie_agent.sim.custom_hardware import (
            build_custom_hardware_machine,
            resolve_custom_hardware_sku,
        )
        custom_spec = resolve_custom_hardware_sku(sku) or {}
        custom_overrides = {
            k: v for k, v in (
                ("ranks_per_node", ranks_per_node), ("inter_node_bw_gbps", inter_node_bw_gbps),
                ("intra_node_bw_gbps", intra_node_bw_gbps), ("intra_package_bw_gbps", intra_package_bw_gbps),
                ("inter_node_bw_util", inter_node_bw_util), ("intra_node_bw_util", intra_node_bw_util),
                ("intra_package_bw_util", intra_package_bw_util), ("inter_node_latency_us", inter_node_latency_us),
                ("intra_node_latency_us", intra_node_latency_us), ("intra_package_latency_us", intra_package_latency_us),
                ("superpod_size", superpod_size), ("superpod_bw_gbps", superpod_bw_gbps),
                ("inter_pod_bw_gbps", inter_pod_bw_gbps), ("intra_bw_4p_gbps", intra_bw_4p_gbps),
                ("intra_bw_8p_gbps", intra_bw_8p_gbps),
            ) if v is not None
        }
        merged_spec = {**custom_spec, **hw_raw, "sku": sku}
        merged_spec.pop("num_devices", None)
        machine = build_custom_hardware_machine(
            merged_spec, num_devices=resolved_devices, **custom_overrides,
        )
    elif sku in DERIVED_ASCEND_SKUS:
        from mindie_agent.sim.hardware_derivation import derive_hardware_sku
        spec = DERIVED_ASCEND_SKUS[sku]
        base_machine = materialize_ascend({**machine_input, "sku": spec["base"]})
        derived_dict = derive_hardware_sku(
            base_machine,
            sku=sku,
            aic_count=spec["aic_count"],
            memory_bytes=spec["memory_bytes"],
        ).to_dict()
        machine = {
            **base_machine,
            **derived_dict,
            "sku": sku,
            "device": deepcopy(derived_dict["devices"][0]),
        }
    else:
        machine = materialize_ascend(machine_input)
    if preset:
        machine = {**machine, "topology_preset": preset}
    return sku, backend, machine


_KPOOL_ALLOWED_INDEXER_KV_DTYPES = frozenset({
    "auto", "bf16", "fp8", "fp8_e4m3",
})


def _canonicalize_cache_dtype(dtype: str | None) -> str | None:
    if dtype is None:
        return None
    norm = str(dtype).strip().lower()
    return _CACHE_DTYPE_ALIASES.get(norm, norm)


def _apply_cache_dtype_overrides(
    model_spec: Any,
    *,
    kv_cache_dtype: str | None,
    indexer_kv_dtype: str | None,
) -> Any:
    """Apply and validate KV & indexer cache dtype/scale overrides onto ModelSpec."""
    from dataclasses import replace as _replace

    from mindie_agent.sim.schema.common import dtype_bytes
    from mindie_agent.sim.schema.model_types import QuantSpec

    has_kpool = any(
        int(getattr(lp, "index_kpool", 1) or 1) > 1
        for lp in getattr(model_spec, "layer_plans", ())
    )
    if kv_cache_dtype is None and indexer_kv_dtype is None:
        if model_spec.quant is None:
            return model_spec
        cur_kv = _canonicalize_cache_dtype(model_spec.quant.kv_dtype) or model_spec.quant.kv_dtype
        cur_idx = _canonicalize_cache_dtype(model_spec.quant.index_dtype) or model_spec.quant.index_dtype
        if has_kpool and cur_idx not in {"bf16", "fp8", "fp8_e4m3"}:
            raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{cur_idx}")
        cur_scale = model_spec.quant.index_scale_dtype
        if has_kpool and cur_idx in {"fp8", "fp8_e4m3"} and str(cur_scale or "") in {"", "none"}:
            cur_scale = "fp32"
        if (cur_kv != model_spec.quant.kv_dtype
                or cur_idx != model_spec.quant.index_dtype
                or cur_scale != model_spec.quant.index_scale_dtype
                or str(model_spec.kv_dtype) != str(cur_kv)):
            return _replace(
                model_spec,
                kv_dtype=str(cur_kv),
                quant=_replace(
                    model_spec.quant, kv_dtype=cur_kv,
                    index_dtype=cur_idx, index_scale_dtype=cur_scale,
                ),
            )
        return model_spec

    kv_raw = _canonicalize_cache_dtype(kv_cache_dtype)
    idx_raw = _canonicalize_cache_dtype(indexer_kv_dtype)
    if has_kpool and idx_raw is not None and idx_raw not in _KPOOL_ALLOWED_INDEXER_KV_DTYPES:
        raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{idx_raw}")

    quant = model_spec.quant
    act = str(model_spec.activation_dtype or "bf16")
    if quant is None:
        quant = QuantSpec(
            name=act, weight_format=act, activation_format=act,
            expert_weight_format=act, kv_dtype=act, index_dtype=act,
            index_scale_dtype="none", native_format=act,
        )

    resolved_kv = (_canonicalize_cache_dtype(quant.kv_dtype) or act) if kv_raw in {None, "", "auto"} else kv_raw
    if idx_raw == "auto" and has_kpool:
        # Upstream ``glm5next/attention.py:115``: ``auto`` selects BF16 (no scales).
        resolved_idx = "bf16"
    elif idx_raw in {None, "", "auto"}:
        resolved_idx = _canonicalize_cache_dtype(quant.index_dtype) or act
    else:
        resolved_idx = idx_raw
    if has_kpool and str(resolved_idx).strip().lower() not in {"bf16", "fp8", "fp8_e4m3"}:
        raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{resolved_idx}")
    if kv_raw not in {None, "", "auto", "turboquant_4bit_nc"}:
        dtype_bytes(resolved_kv)
    if idx_raw not in {None, "", "auto"}:
        dtype_bytes(resolved_idx)

    resolved_scale = quant.index_scale_dtype
    if has_kpool:
        idx_norm = str(resolved_idx).strip().lower()
        if idx_norm in {"fp8", "fp8_e4m3"}:
            # Upstream ``glm5next/kv_cache.py:117`` & ``indexer_kpool.py:1039``:
            # GLM KPool FP8 cache requires one FP32 per-pool scale.
            resolved_scale = "fp32"
        elif idx_norm == "bf16":
            resolved_scale = "none"

    updated = _replace(
        quant,
        kv_dtype=resolved_kv,
        index_dtype=resolved_idx,
        index_scale_dtype=resolved_scale,
    )
    metadata = dict(model_spec.metadata)
    if resolved_kv == "turboquant_4bit_nc":
        layer_formats = dict(metadata.get("layer_cache_representations") or {})
        for plan in model_spec.layer_plans:
            if plan.attention != "mla":
                continue
            packet = {
                "dtype": "uint8", "packed_elements": 2,
                "group_size": plan.kv_lora_rank, "scale_dtype": "fp16",
                "suffix_elements": 0 if plan.mla_variant == "latent_mqa" else plan.qk_rope_head_dim,
            }
            layer_formats[str(plan.index)] = {
                **layer_formats.get(str(plan.index), {}),
                **dict.fromkeys(("mla_kv", "window", "compressed_kv"), packet),
            }
        metadata["layer_cache_representations"] = layer_formats
    return _replace(model_spec, quant=updated, kv_dtype=str(updated.kv_dtype), metadata=tuple(metadata.items()))


def _apply_cp_and_tutorial_flags(
    runtime_meta: dict[str, Any],
    *,
    model_spec: Any,
    parallel_dict: Mapping[str, Any],
    enable_flashcomm1: bool | None,
    enable_fused_mc2: int | None,
    enable_prefill_mc2: bool | None,
    enable_pcp_o_proj_weight_sharding: bool,
    enable_sfa_dcp_sharded_indexer: bool | None,
    dcp_q_replicate: bool,
) -> None:
    """Attach tutorial execution flags and non-blocking KV-replication metadata."""
    from mindie_agent.sim.catalog.context_parallel import (
        kv_cache_replication_info,
        legal_vllm_ascend_dcp_values,
        validate_vllm_ascend_dcp_codomain,
    )
    from mindie_agent.sim.schema.parallel import ParallelSpec

    additional = dict(runtime_meta.get("additional_config") or {})
    if enable_flashcomm1 is not None:
        additional["enable_flashcomm1"] = bool(enable_flashcomm1)
    if enable_fused_mc2 is not None:
        additional["enable_fused_mc2"] = int(enable_fused_mc2)
    if enable_prefill_mc2 is not None:
        additional["enable_prefill_mc2"] = bool(enable_prefill_mc2)
    if additional:
        runtime_meta["additional_config"] = additional
    if enable_pcp_o_proj_weight_sharding:
        runtime_meta["enable_pcp_o_proj_weight_sharding"] = True
    if enable_sfa_dcp_sharded_indexer is not None:
        runtime_meta["enable_sfa_dcp_sharded_indexer"] = bool(enable_sfa_dcp_sharded_indexer)
    if dcp_q_replicate:
        runtime_meta["dcp_q_replicate"] = True
    p_spec = ParallelSpec.from_mapping(parallel_dict)
    kv_rep = kv_cache_replication_info(model_spec, p_spec)
    runtime_meta["kv_cache_replicated_tp"] = bool(kv_rep["kv_cache_replicated_tp"])
    runtime_meta["kv_cache_replication_factor"] = int(kv_rep["kv_cache_replication_factor"])
    runtime_meta["canonical_kv_sharding"] = str(kv_rep["canonical_kv_sharding"])
    dcp_ok, dcp_reason = validate_vllm_ascend_dcp_codomain(model_spec, p_spec)
    runtime_meta["vllm_ascend_dcp_codomain_ok"] = bool(dcp_ok)
    if dcp_reason:
        runtime_meta["vllm_ascend_dcp_codomain_reason"] = str(dcp_reason)
    runtime_meta["vllm_ascend_dcp_legal_values"] = list(
        legal_vllm_ascend_dcp_values(model_spec, tp=p_spec.tp, pcp=p_spec.pcp)
    )
    runtime_meta["dcp_reuses_tp_ranks"] = bool(
        p_spec.cp > 1 and p_spec.pcp == 1 and not p_spec.cp_spans_dp
    )


def _missing_scenario_error(fields: Sequence[str]) -> ModelingError:
    return ModelingError(
        "missing_required_scenario_fields:" + ",".join(fields) + " — specify explicitly or ask the user"
    )


def _resolve_parallel_axes(
    *,
    tp: int | None,
    dp: int | None,
    ep: int | None,
    pp: int | None,
    pcp: int | None,
    dcp: int | None,
    parallel: str | Mapping[str, Any] | None,
    deployment: str | None,
    role: str | None = None,
    num_devices: int | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
) -> tuple[dict[str, int | None], bool]:
    """Resolve explicit parallel axes or detect Domain-3 auto-optimal search."""
    if deployment is not None:
        validate_deployment_mode(deployment)
    eff_dep_raw = deployment if deployment is not None else role
    is_pd_prefill = bool(
        eff_dep_raw is not None and str(eff_dep_raw).strip().lower() == "pd_prefill"
    )
    raw_axes: dict[str, int | None] = {
        "tp": tp, "dp": dp, "ep": ep, "pp": pp, "pcp": pcp, "dcp": dcp,
    }
    parallel_mode: str | None = None
    if isinstance(parallel, Mapping):
        allowed_keys = set(_PARALLEL_AXES) | {"cp"}
        unknown_keys = sorted(str(k) for k in parallel if str(k) not in allowed_keys)
        if unknown_keys:
            raise ModelingError(f"unknown_parallel_axis:{','.join(unknown_keys)}")
        for axis in _PARALLEL_AXES:
            if axis in parallel and raw_axes[axis] is None:
                raw_axes[axis] = int(parallel[axis])
        if "cp" in parallel and raw_axes["dcp"] is None:
            raw_axes["dcp"] = int(parallel["cp"])
    elif parallel is not None:
        parallel_mode = str(parallel).strip().lower()
        if parallel_mode not in {"auto", "fixed"}:
            raise ModelingError(f"invalid_parallel_mode:{parallel}")

    for name, val in raw_axes.items():
        if val is not None and int(val) <= 0:
            raise ModelingError(f"invalid_parallel_dimension:{name}={val}")

    any_pinned = any(v is not None for v in raw_axes.values())
    has_sla_budget = (ttft_slo_ms is not None) if is_pd_prefill else (tpot_slo_ms is not None)
    has_full_serving_budget = (
        num_devices is not None
        and prompt_tokens is not None
        and output_tokens is not None
        and has_sla_budget
    )
    auto_mode = (
        parallel_mode == "auto"
        or (parallel_mode is None and not any_pinned and has_full_serving_budget)
    )
    if auto_mode:
        sla_field = ("ttft_slo_ms", ttft_slo_ms) if is_pd_prefill else ("tpot_slo_ms", tpot_slo_ms)
        missing = [
            name for name, val in (
                ("num_devices", num_devices),
                ("prompt_tokens", prompt_tokens),
                ("output_tokens", output_tokens),
                sla_field,
            ) if val is None
        ]
        if missing:
            raise _missing_scenario_error(missing)
        pinned = {k: int(v) for k, v in raw_axes.items() if v is not None}
        return pinned, True

    resolved = {k: int(v if v is not None else DEFAULT_PARALLEL) for k, v in raw_axes.items()}
    ep_v, dp_v, tp_v, pcp_v = resolved["ep"], resolved["dp"], resolved["tp"], resolved["pcp"]
    if not (ep_v == 1 or (dp_v * tp_v * pcp_v) % ep_v == 0 or ep_v == dp_v * tp_v):
        raise ModelingError(f"invalid_ep_partition:ep={ep_v},dp={dp_v},tp={tp_v}")
    return resolved, False


def _resolve_scenario_and_slo(
    *,
    prompt_tokens: int | None,
    output_tokens: int | None,
    concurrency: int | None,
    prefix_tokens: int,
    arrival_gap_ms: float,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    require_scenario: bool,
    model_limit: int,
    max_model_len: int | None,
    mtp_tokens: int,
    max_num_seqs: int | None,
    max_num_batched_tokens: int | None,
    prefix_cache_key: str,
    role: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float], int, int, int, bool]:
    """Validate Domain-1 scenario & SLO inputs without guessing prompt/output/SLA."""
    if ttft_slo_ms is not None and float(ttft_slo_ms) <= 0.0:
        raise ModelingError(f"invalid_ttft_slo_ms:{ttft_slo_ms}")
    if tpot_slo_ms is not None and float(tpot_slo_ms) <= 0.0:
        raise ModelingError(f"invalid_tpot_slo_ms:{tpot_slo_ms}")
    if require_scenario:
        missing = [
            name for name, val in (
                ("prompt_tokens", prompt_tokens),
                ("output_tokens", output_tokens),
            ) if val is None
        ]
        if missing:
            raise _missing_scenario_error(missing)
    if (prompt_tokens is None) != (output_tokens is None):
        raise _missing_scenario_error(
            ("prompt_tokens",) if prompt_tokens is None else ("output_tokens",)
        )
    if prompt_tokens is None and int(prefix_tokens) > 0:
        raise _missing_scenario_error(("prompt_tokens", "output_tokens"))

    scenario_declared = prompt_tokens is not None and output_tokens is not None
    eff_conc = int(concurrency) if concurrency is not None else DEFAULT_CONCURRENCY
    if eff_conc <= 0:
        raise ModelingError("invalid_workload_dimensions")
    if scenario_declared:
        eff_prompt, eff_output = int(prompt_tokens), int(output_tokens)
        if eff_prompt <= 0 or eff_output <= 0:
            raise ModelingError("invalid_workload_dimensions")
        if int(prefix_tokens) < 0 or int(prefix_tokens) > eff_prompt:
            raise ModelingError("invalid_prefix_tokens")
    else:
        eff_prompt, eff_output = 1, 1

    required_len = eff_prompt + eff_output
    if model_limit > 0 and required_len > model_limit and (
        max_model_len is None or int(max_model_len) <= model_limit
    ):
        raise ModelingError(
            f"workload_exceeds_model_max_position_embeddings:{required_len}>{model_limit}"
        )
    if max_model_len is not None:
        if int(max_model_len) < required_len:
            raise ModelingError(
                f"max_model_len_smaller_than_workload:{max_model_len}<{required_len}"
            )
        resolved_max_model_len = int(max_model_len)
    else:
        resolved_max_model_len = max(DEFAULT_MAX_MODEL_LEN, required_len)

    verify_width = 1 + max(0, mtp_tokens)
    default_max_seqs = (
        PD_DECODE_DEFAULT_MAX_SEQS if role == "pd_decode" else MIN_DEFAULT_MAX_SEQS
    )
    resolved_max_seqs = (
        int(max_num_seqs) if max_num_seqs is not None else max(eff_conc, default_max_seqs)
    )
    if max_num_batched_tokens is not None:
        resolved_max_batched = int(max_num_batched_tokens)
    elif role == "pd_decode":
        # Decode instances never batch full prompt_tokens * concurrency; size by
        # decode verification rows so 128K-context PD decode does not OOM HBM.
        resolved_max_batched = max(
            resolved_max_seqs * verify_width,
            PD_DECODE_MIN_BATCHED_TOKENS,
        )
    else:
        resolved_max_batched = max(eff_prompt * eff_conc, MIN_DEFAULT_MAX_BATCHED_TOKENS)
    requests = [
        {
            "id": ("__structure_probe__" if not scenario_declared and concurrency is None
                   else f"req-{idx}"),
            "arrival_ms": float(idx * float(arrival_gap_ms)),
            "prompt_tokens": eff_prompt,
            "output_tokens": eff_output,
            "prefix_tokens": int(prefix_tokens) if scenario_declared else 0,
            "prefix_cache_key": str(prefix_cache_key),
        }
        for idx in range(eff_conc)
    ]
    slo_dict: dict[str, float] = {}
    if ttft_slo_ms is not None:
        slo_dict["ttft_ms"] = float(ttft_slo_ms)
    if tpot_slo_ms is not None:
        slo_dict["tpot_ms"] = float(tpot_slo_ms)
    return (
        requests, slo_dict, resolved_max_model_len,
        resolved_max_seqs, resolved_max_batched, scenario_declared,
    )


def _resolve_bool_feature(
    *,
    raw_eager: bool,
    explicit: bool | None,
    excluded: bool = False,
    profile_on: bool = False,
    structural_on: bool = False,
    profile_source: str = "profile",
) -> tuple[bool, str]:
    """Resolve one opt-out Domain-2 boolean feature with explicit provenance."""
    if raw_eager:
        return False, "raw_eager"
    if explicit is not None:
        return bool(explicit), "explicit"
    if excluded:
        return False, "excluded"
    if profile_on:
        return True, profile_source
    if structural_on:
        return True, "structural"
    return False, "default"


def _model_mla_prolog_eligible(
    model_spec: ModelSpec,
    *,
    arch: str,
    pcp: int,
    enable_mlapo: bool = False,
    role: str | None = None,
    is_strided_kv_cache: bool | None = None,
) -> bool:
    """Use the stack's sealed-ABI MLA caller selection for shipping policy."""
    if not arch:
        return False
    layers = tuple(
        plan for plan in model_spec.layer_plans
        if plan.attention == "mla" and plan.q_lora_rank > 0 and plan.mla_variant != "latent_mqa"
    )
    if not layers:
        return False
    act_dtype = (model_spec.activation_dtype or "bf16").lower()
    quant = model_spec.quant
    weight_quant = (quant.weight_format if quant is not None else model_spec.weight_dtype).lower() or act_dtype
    int8_kv = quant is not None and quant.kv_dtype.lower() == "int8"
    kv_tag = str(dict(model_spec.metadata).get("kv_cache_tag") or "").strip().lower()
    fa_quant = int8_kv and ("faquant" in kv_tag or "fakquant" in kv_tag)
    options = {"mlapo": enable_mlapo, "role": str(role or "").strip().lower()}
    registry = default_abi_registry()
    arch = arch.strip().upper()
    for plan in layers:
        strided = (is_strided_kv_cache if is_strided_kv_cache is not None
                   else plan.cache_kind == "dense" and not fa_quant)
        mode = _mla_preprocess_mode(
            plan, hw=arch, phase="decode", num_tokens=1, pcp=pcp,
            eff_opts=options, sparse=bool(plan.indexer), strided=strided,
            act_dtype=act_dtype, weight_quant=weight_quant, is_w4a8=(weight_quant == "int4"),
            is_int8_kv=int8_kv, has_kv_scale=(int8_kv if plan.indexer else fa_quant),
            input_size=model_spec.hidden_size, registry=registry,
        )
        if mode not in {"prolog_v3", "prolog_v3_learned_rope_tail", "mlapo"}:
            return False
    return True


def _resolve_shipping_mlapo_and_collective(
    *,
    production: bool,
    arch: str,
    model_spec: Any,
    prof: Mapping[str, Any],
    exclude_set: frozenset[str],
    norm_role: str | None,
    pcp: int,
) -> tuple[bool, dict[str, Any] | None]:
    """Resolve shipping MLAPO eligibility via canonical M1 predicate & structural collective policy."""
    env_mlapo = str((prof.get("env") or {}).get("VLLM_ASCEND_ENABLE_MLAPO", "")).strip().lower()
    mlapo_active = bool(
        production
        and arch
        and "mla_prolog_fusion" not in exclude_set
        and norm_role != "pd_prefill"
        and int(pcp) == 1
        and (not prof or env_mlapo not in {"0", "false", "no"})
        and _model_mla_prolog_eligible(
            model_spec, arch=arch, pcp=int(pcp), enable_mlapo=True, role=norm_role,
        )
    )
    collective_policy = (
        deepcopy(prof["shipping_collective_policy"])
        if prof.get("shipping_collective_policy")
        else shipping_collective_policy(arch, role=norm_role, model=model_spec)
        if (production and arch)
        else None
    )
    return mlapo_active, collective_policy


def _resolve_domain2_policy(
    *,
    sku: str,
    hardware_backend: str,
    production: bool,
    va_recommended: bool | None,
    raw_eager: bool,
    va_profile: Mapping[str, Any] | None,
    model_spec: Any,
    axes: Mapping[str, int],
    sp: bool | None,
    graph_capture_mode: str | None,
    enable_torch_compile: bool | None,
    multistream_overlap_shared_expert: bool | None,
    engram_cpu_offload: bool | None,
    enable_shared_expert_dp: bool | None,
    enable_flashcomm1: bool | None,
    enable_fused_mc2: int | None,
    enable_prefill_mc2: bool | None,
    mtp_tokens: int,
    mtp_source: str,
    exclude_set: frozenset[str],
    notes: list[dict[str, Any]],
    canonical_track: str = "shipping",
    norm_role: str | None = None,
) -> dict[str, Any]:
    """Resolve Domain-2 model-intrinsic offload & production stack features (opt-out only)."""
    prof = va_profile or {}
    prof_flags = dict(prof.get("tutorial_flags") or {})
    arch = _arch_key(sku) if hardware_backend == "ascend" else ""
    allow_shipping_workarounds = canonical_track in {"shipping", "proposed"}
    explicit_sp_flag = (sp is not None) or (enable_flashcomm1 is not None)
    eff_sp = bool(enable_flashcomm1) if sp is None and enable_flashcomm1 is not None else sp
    architectural_sp = (
        raw_eager and axes["pcp"] > 1 and axes["tp"] > 1
        and any(plan.attention == "kda" for plan in model_spec.layer_plans)
    )

    resolved_mso, mso_src = _resolve_bool_feature(
        raw_eager=raw_eager, explicit=multistream_overlap_shared_expert,
        excluded="shared_expert_multistream_overlap" in exclude_set,
        profile_on=bool(production and axes["ep"] > 1 and prof.get("multistream_overlap_shared_expert", False)),
    )
    resolved_engram, engram_src = _resolve_bool_feature(
        raw_eager=raw_eager, explicit=engram_cpu_offload,
        profile_on=bool(production and prof.get("engram_cpu_offload", False)),
        structural_on=bool(production and getattr(model_spec, "engram", None) is not None),
    )
    resolved_se_dp, se_dp_src = _resolve_bool_feature(
        raw_eager=raw_eager, explicit=enable_shared_expert_dp,
        profile_on=bool(production and prof_flags.get("enable_shared_expert_dp")),
    )
    resolved_flashcomm1 = (
        None if raw_eager else
        bool(enable_flashcomm1) if enable_flashcomm1 is not None else
        None if "sequence_parallel" in exclude_set else
        bool(prof_flags["enable_flashcomm1"]) if (production and "enable_flashcomm1" in prof_flags) else None
    )
    prof_fused_mc2 = prof_flags.get("enable_fused_mc2")
    use_prof_fused_mc2 = (
        production and prof_fused_mc2 is not None
        and (allow_shipping_workarounds or int(prof_fused_mc2) != 0)
    )
    resolved_fused_mc2 = (
        None if raw_eager else
        int(enable_fused_mc2) if enable_fused_mc2 is not None else
        None if "cann_megamoe_fusion" in exclude_set else
        int(prof_fused_mc2) if use_prof_fused_mc2 else None
    )
    moe_route = resolve_moe_route_policy(
        arch=arch,
        model=model_spec,
        requested_fused_mc2=resolved_fused_mc2,
        requested_mso=resolved_mso,
        tp=int(axes.get("tp", 1)),
        enable_shared_expert_dp=resolved_se_dp,
        strict_level3=(not raw_eager and enable_fused_mc2 == FUSED_MC2_MEGAMOE_SHARED),
    )
    resolved_fused_mc2 = moe_route["effective_enable_fused_mc2"]
    if moe_route["mutex_disabled_mso"]:
        resolved_mso, mso_src = False, "disabled_by_fused_mc2_mutex"
    else:
        resolved_mso = bool(moe_route["effective_multistream_overlap_shared_expert"])
    resolved_prefill_mc2 = (
        None if raw_eager else
        bool(enable_prefill_mc2) if enable_prefill_mc2 is not None else
        bool(prof_flags["enable_prefill_mc2"]) if (production and "enable_prefill_mc2" in prof_flags) else None
    )
    sp_profile_on = (
        bool(_supports_sequence_parallel(
            model_spec, va_profile,
            tp=axes["tp"], ep=axes["ep"], pp=axes["pp"], pcp=axes["pcp"], notes=notes,
        ))
        if (not raw_eager and eff_sp is None and "sequence_parallel" not in exclude_set
            and production and va_profile is not None)
        else False
    )
    resolved_sp, sp_src = _resolve_bool_feature(
        raw_eager=raw_eager and eff_sp is None and not architectural_sp, explicit=eff_sp,
        excluded="sequence_parallel" in exclude_set,
        profile_on=sp_profile_on, profile_source="production", structural_on=architectural_sp,
    )
    documented_capture = prof.get("graph_capture_mode")
    resolved_capture, cap_src = (
        ("none", "raw_eager") if raw_eager else
        (str(graph_capture_mode), "explicit") if graph_capture_mode is not None else
        ("none", "excluded") if "aclgraph_decode_capture" in exclude_set else
        (str(documented_capture), "profile") if (production and documented_capture in {"full", "piecewise", "none"}) else
        ("full", "production_default") if production else
        ("none", "none")
    )

    supports_compile = bool(dict(model_spec.catalog_facts).get("supports_torch_compile", True))
    initial_compile = (
        False if raw_eager else
        bool(enable_torch_compile) if enable_torch_compile is not None else supports_compile
    )
    tutorial_applied = {
        k: v for k, v in (
            ("enable_shared_expert_dp", resolved_se_dp or None),
            ("enable_flashcomm1", resolved_flashcomm1),
            ("enable_fused_mc2", resolved_fused_mc2),
            ("enable_prefill_mc2", resolved_prefill_mc2),
        ) if v is not None
    }
    mlapo_active, collective_policy = _resolve_shipping_mlapo_and_collective(
        production=production, arch=arch, model_spec=model_spec, prof=prof,
        exclude_set=exclude_set, norm_role=norm_role,
        pcp=int(axes.get("pcp", 1)),
    )
    policy = {
        "backend": hardware_backend, "production": bool(production),
        "va_recommended": va_recommended, "raw_eager": bool(raw_eager),
        "automatic_optional_fusions": bool(not raw_eager and va_recommended is not False),
        "sp": bool(resolved_sp), "sp_source": sp_src,
        "graph_capture_mode": str(resolved_capture), "capture_source": cap_src,
        "enable_torch_compile": initial_compile,
        "engram_cpu_offload": bool(resolved_engram), "engram_cpu_offload_source": engram_src,
        "multistream_overlap_shared_expert": bool(resolved_mso), "mso_source": mso_src,
        "enable_shared_expert_dp": bool(resolved_se_dp), "enable_shared_expert_dp_source": se_dp_src,
        "mlapo": mlapo_active,
        "moe_route": moe_route,
        **({"shipping_collective_policy": collective_policy} if collective_policy else {}),
        "tutorial_flags_applied": tutorial_applied,
        "mtp_proposal_tokens": int(mtp_tokens), "mtp_source": str(mtp_source),
        "recommended_mtp_proposal_tokens": int(prof.get("mtp_proposal_tokens", 0) or 0),
        "profile": str(prof.get("model", "")) if va_profile else "",
        "priority": "raw_eager > explicit caller > exclude_optimizations > documented profile > structural defaults",
    }
    return {
        "mso": resolved_mso, "engram_offload": resolved_engram,
        "enable_shared_expert_dp": resolved_se_dp,
        "enable_flashcomm1": resolved_flashcomm1, "enable_fused_mc2": resolved_fused_mc2,
        "enable_prefill_mc2": resolved_prefill_mc2,
        "moe_route": moe_route, "shipping_collective_policy": collective_policy,
        "sp": resolved_sp, "explicit_sp": explicit_sp_flag,
        "graph_capture_mode": resolved_capture, "enable_torch_compile": initial_compile,
        "execution_policy": policy,
    }


def _apply_va_profile_lowerings(
    runtime_dict: dict[str, Any],
    runtime_meta: dict[str, Any],
    *,
    model_spec: Any,
    va_profile: Mapping[str, Any],
    sku: str,
    excluded_selectors: frozenset[str],
    excluded_passes: frozenset[str],
    notes: list[dict[str, Any]],
    machine: Any = None,
) -> None:
    """Attach documented vLLM-Ascend profile compilation config, env, and lowerings."""
    runtime_meta["va_recommended"] = True
    runtime_meta["va_profile"] = deepcopy(dict(va_profile))
    compilation = va_profile.get("compilation_config")
    if (isinstance(compilation, dict)
            and str(compilation.get("cudagraph_mode") or "").upper() in {"FULL", "FULL_DECODE_ONLY"}
            and str(runtime_dict.get("graph_capture_mode")) == "full"):
        runtime_dict["compilation_config"] = deepcopy(compilation)
    all2all = va_profile.get("all2all_backend")
    if isinstance(all2all, str) and all2all:
        runtime_dict["all2all_backend"] = all2all
    runtime_meta["va_env"] = dict(va_profile["env"])
    if va_profile.get("shipping_collective_policy"):
        runtime_meta["shipping_collective_policy"] = deepcopy(va_profile["shipping_collective_policy"])
    runtime_meta["va_recommended_mtp_proposal_tokens"] = int(va_profile["mtp_proposal_tokens"])
    passes: tuple[str, ...] = ()
    if needs_activation_quantization(model_spec):
        passes = ("activation_quantization", "norm_quant")
        runtime_dict["lowering_passes"] = list(passes)
    if excluded_passes:
        passes = tuple(name for name in passes if name not in excluded_passes)
        if passes:
            runtime_dict["lowering_passes"] = list(passes)
        else:
            runtime_dict.pop("lowering_passes", None)
    norm_facts = dict(model_spec.catalog_facts).get("normalization", {})
    if (
        model_spec.activation_dtype == "bf16"
        and not norm_facts.get("norm_weight_offset", 0.0)
        and "add_rmsnorm" not in excluded_selectors
        and "residual_norm" not in excluded_passes
        and "residual_norm" not in passes
    ):
        passes = (*passes, "residual_norm")
        runtime_dict["lowering_passes"] = list(passes)
    del sku, notes, machine
    runtime_dict["metadata"] = runtime_meta


def _finalize_stack_runtime_policy(
    runtime_dict: dict[str, Any],
    *,
    ascend_backend: bool,
    raw_eager: bool,
    va_recommended: bool | None,
    mechanism_track_active: bool,
    sku: str,
    model_spec: Any,
    axes: Mapping[str, int],
    norm_role: str | None,
    prior_kernels: Mapping[str, set[str]],
) -> None:
    """Enforce MoE/weight-NZ/collective invariants, finalize compilation spine, and sync policy."""
    if ascend_backend and not raw_eager:
        arch = _arch_key(sku)
        runtime_meta = dict(runtime_dict.get("metadata") or {})
        if va_recommended is not False or mechanism_track_active:
            additional_cfg = dict(runtime_meta.get("additional_config") or {})
            apply_arch_weight_nz_policy(additional_cfg, arch=arch, model_spec=model_spec)
            if additional_cfg:
                runtime_meta["additional_config"] = additional_cfg
            elif "additional_config" in runtime_meta:
                runtime_meta.pop("additional_config", None)
            if "shipping_collective_policy" not in runtime_meta:
                runtime_meta["shipping_collective_policy"] = shipping_collective_policy(
                    arch, role=norm_role,
                )
            runtime_dict["metadata"] = runtime_meta
        sync_moe_route_on_runtime(
            runtime_dict, arch=arch, model_spec=model_spec, tp=axes["tp"],
        )

    finalize_compilation_spine(runtime_dict, raw_eager=raw_eager)
    stamp_stack_profile_origins(runtime_dict, prior_keys=prior_kernels)
    runtime_meta = dict(runtime_dict.get("metadata") or {})
    policy = dict(runtime_meta.get("execution_policy") or {})
    policy["multistream_overlap_shared_expert"] = bool(
        runtime_dict.get("multistream_overlap_shared_expert", False)
    )
    policy["engram_cpu_offload"] = bool(runtime_dict.get("engram_cpu_offload", False))
    policy["sp"] = bool(runtime_meta.get("sp", False))
    if "moe_route" in runtime_meta:
        policy["moe_route"] = runtime_meta["moe_route"]
        eff_mc2 = runtime_meta["moe_route"].get("effective_enable_fused_mc2")
        if eff_mc2 is not None:
            t_flags = dict(policy.get("tutorial_flags_applied") or {})
            t_flags["enable_fused_mc2"] = int(eff_mc2)
            policy["tutorial_flags_applied"] = t_flags
    if "shipping_collective_policy" in runtime_meta:
        policy["shipping_collective_policy"] = runtime_meta["shipping_collective_policy"]
    lowerings_final = (runtime_dict.get("kernels") or {}).get("lowerings") or {}
    policy["mlapo"] = bool(
        not raw_eager
        and norm_role != "pd_prefill"
        and int(axes.get("pcp", 1)) == 1
        and "mla_prolog" in lowerings_final
    )
    runtime_meta["execution_policy"] = policy
    runtime_dict["metadata"] = runtime_meta


def _adapter_track_for(
    canonical_track: str, *, raw_eager: bool, stack_id: str, supported_tracks: Sequence[str],
) -> StackTrack:
    """Enforce canonical ``StackTrack`` strictly; fail closed on unsupported tracks."""
    del stack_id
    requested = "eager" if raw_eager else str(canonical_track or "").strip().lower()
    if requested not in STACK_TRACKS:
        raise ModelingError(f"unsupported_stack_track:{requested}:{tuple(supported_tracks)}")
    if requested not in set(supported_tracks):
        raise ModelingError(f"unsupported_stack_track:{requested}:{tuple(supported_tracks)}")
    return requested  # type: ignore[return-value]


def _effective_stack_profile_key(
    runtime_stack: str | Path | Mapping[str, Any] | None,
    stack_id: str,
) -> str | Path | Mapping[str, Any]:
    if isinstance(runtime_stack, (Path, Mapping)):
        return runtime_stack
    if isinstance(runtime_stack, str):
        stripped = runtime_stack.strip()
        if stripped.endswith(".json") or Path(stripped).is_file():
            return stripped
    if stack_id == "raw-eager":
        return "raw_eager"
    return stack_id


def _apply_language_stack_runtime_options(
    requested_options: dict[str, Any],
    runtime_options: Mapping[str, Any],
    policy_options: Mapping[str, Any],
    scenario_options: Mapping[str, Any],
) -> None:
    if runtime_options.get("enable_chunked_prefill") is not None:
        cp_flag = bool(runtime_options["enable_chunked_prefill"])
        requested_options["enable_chunked_prefill"] = cp_flag
        requested_options["chunked_prefill"] = cp_flag
    if runtime_options.get("async_scheduling") is not None:
        requested_options["async_scheduling"] = bool(runtime_options["async_scheduling"])
    if runtime_options.get("draft_enforce_eager") is not None:
        eager_draft = bool(runtime_options["draft_enforce_eager"])
        requested_options["draft_enforce_eager"] = eager_draft
        requested_options["enforce_eager_draft"] = eager_draft
    if runtime_options.get("recover_ssm") is not None:
        requested_options["use_replayssm"] = bool(runtime_options["recover_ssm"])
        requested_options["recover_ssm"] = bool(runtime_options["recover_ssm"])
    if runtime_options.get("max_num_batched_tokens") is not None:
        requested_options["max_num_batched_tokens"] = int(runtime_options["max_num_batched_tokens"])
    if scenario_options.get("prompt_tokens") is not None:
        requested_options["prompt_tokens"] = int(scenario_options["prompt_tokens"])
    if runtime_options.get("pp_layer_partition") is not None:
        requested_options["pp_layer_partition"] = tuple(int(x) for x in runtime_options["pp_layer_partition"])
    if runtime_options.get("draft_max_model_len") is not None:
        requested_options["draft_max_model_len"] = int(runtime_options["draft_max_model_len"])
    if policy_options.get("sp") is not None:
        requested_options["sp"] = bool(policy_options["sp"])
    raw_cg = policy_options.get("graph_capture_mode")
    if raw_cg is not None:
        requested_options["cudagraph_mode"] = raw_cg.upper()
    for flag in (
        "enable_torch_compile", "enable_flashcomm1", "enable_prefill_mc2",
        "enable_shared_expert_dp", "enable_npugraph_ex", "enable_dbo",
        "enable_pcp_o_proj_weight_sharding", "enable_sfa_dcp_sharded_indexer", "dcp_q_replicate",
    ):
        value = policy_options.get(flag, runtime_options.get(flag))
        if value is not None:
            requested_options[flag] = bool(value)
    requested_options["enable_prefix_caching"] = runtime_options.get("prefix_cache_mode") == "shared"
    if policy_options.get("enable_fused_mc2") is not None:
        requested_options["enable_fused_mc2"] = int(policy_options["enable_fused_mc2"])
    if policy_options.get("multistream_overlap_shared_expert") is not None:
        requested_options["multistream_overlap_shared_expert"] = bool(policy_options["multistream_overlap_shared_expert"])
    if policy_options.get("engram_cpu_offload") is not None:
        requested_options["engram_cpu_offload"] = bool(policy_options["engram_cpu_offload"])


def _prepare_stack_binding(
    *,
    adapter: Any,
    model_spec: Any,
    checkpoint_map: Any,
    target_quant_projection: str,
    machine: Mapping[str, Any],
    axes: Mapping[str, int],
    workload_domain: str,
    work_unit_kind: str,
    canonical_track: str,
    raw_eager: bool,
    norm_role: str | None,
    mtp_tokens: int,
    mtp_acceptance_length: float | None = None,
    resolved_max_seqs: int,
    resolved_block_size: int,
    model_options: Mapping[str, Any],
    policy_options: Mapping[str, Any],
    runtime_options: Mapping[str, Any],
    scenario_options: Mapping[str, Any],
    stack_options: Mapping[str, Any],
) -> tuple[Any, int, dict[str, Any]]:
    cap = adapter.capabilities()
    hw_obj = parse_hardware(machine)
    parallel_obj = ParallelSpec(
        dp=int(axes["dp"]), tp=int(axes["tp"]), pp=int(axes["pp"]),
        ep=int(axes["ep"]), cp=int(axes["dcp"]), pcp=int(axes["pcp"]),
    )
    eff_role = norm_role or "colocated"
    adapter_track = _adapter_track_for(
        canonical_track, raw_eager=raw_eager, stack_id=cap.stack_id,
        supported_tracks=cap.supported_tracks,
    )
    stack_phase = stack_options.get("_stack_phase")
    eff_phase = (
        "denoise_step" if workload_domain == "diffusion"
        else (str(stack_phase).strip().lower() if stack_phase else ("prefill" if eff_role == "pd_prefill" else "decode"))
    )
    req_opts: dict[str, Any] = {}
    if workload_domain == "diffusion":
        if stack_options["diffusion_options"] is not None:
            req_opts["diffusion_options"] = dict(stack_options["diffusion_options"])
        if target_quant_projection:
            req_opts["target_quant_projection"] = target_quant_projection
    else:
        req_opts.update({
            "max_num_seqs": int(resolved_max_seqs),
            "kv_block_size": int(resolved_block_size),
            "num_speculative_tokens": int(mtp_tokens),
            "speculative_k": int(mtp_tokens),
            "optimization_mode": "modeling" if canonical_track == "target" else "simulation",
            "phase": eff_phase,
        })
        excl_opts = tuple(sorted(
            str(x).strip() for x in (stack_options.get("exclude_optimizations") or ()) if str(x).strip()
        ))
        if excl_opts:
            req_opts["exclude_optimizations"] = excl_opts
        kv_dtype = model_options.get("kv_cache_dtype") or getattr(model_spec, "kv_dtype", None)
        if kv_dtype:
            req_opts["kv_cache_dtype"] = str(kv_dtype)
        explicit_kv = model_options.get("kv_cache_dtype")
        if explicit_kv and str(explicit_kv).strip().lower() not in {"", "auto"}:
            req_opts["kv_cache_dtype_explicit"] = True
        idx_dtype = model_options.get("indexer_kv_dtype") or (
            getattr(model_spec.quant, "index_dtype", None) if getattr(model_spec, "quant", None) is not None else None
        )
        if idx_dtype:
            req_opts["indexer_kv_dtype"] = str(idx_dtype)
        explicit_idx = model_options.get("indexer_kv_dtype")
        if explicit_idx and str(explicit_idx).strip().lower() not in {"", "auto"}:
            req_opts["indexer_kv_dtype_explicit"] = True
        if mtp_tokens > 0 and mtp_acceptance_length is not None:
            req_opts["mtp_acceptance_length"] = float(mtp_acceptance_length)
        _apply_language_stack_runtime_options(req_opts, runtime_options, policy_options, scenario_options)
        if target_quant_projection:
            req_opts["target_quant_projection"] = target_quant_projection
        if runtime_options.get("spec_method"):
            req_opts["spec_method"] = str(runtime_options["spec_method"]).strip().lower()

    resolved_opts = adapter.resolve_options(
        model_spec, hw_obj, parallel_obj, role=eff_role, track=adapter_track,
        requested_options=req_opts, field_origins={},
    )
    proposal_count = mtp_tokens
    if mtp_tokens > 0:
        _, plan = _resolve_stack_plans(adapter, model_spec, hw_obj, parallel_obj, checkpoint_map,
                                      resolved_opts, role=eff_role, phase=eff_phase)
        proposal_count = plan.scheduling.speculative_proposal_count or mtp_tokens
    # Case assembly uses the effective options and proposal count. The frozen
    # scenario is bound after parsing, when all physical inputs are final.
    binding = {
        "stack_id": cap.stack_id,
        "stack_track": adapter_track,
        "workload_domain": workload_domain,
        "work_unit_kind": work_unit_kind,
        "deployment_mode": eff_role,
        "contract_inputs": {
            "eff_role": eff_role,
            "eff_phase": eff_phase,
            "norm_role": norm_role,
            "requested_options": req_opts,
            "field_origins": {},
            "prompt_tokens": scenario_options.get("prompt_tokens"),
            "concurrency": scenario_options.get("concurrency"),
            "canonical_track": canonical_track,
            "mtp_tokens": int(mtp_tokens),
            "require_scenario": bool(scenario_options.get("require_scenario", False)),
        },
    }
    return resolved_opts, proposal_count, binding


def _apply_stack_operator_defaults(
    runtime_dict: dict[str, Any],
    *,
    model_dict: dict[str, Any],
    model_spec: Any,
    sku: str,
    hardware_backend: str,
    axes: Mapping[str, int],
    notes: list[dict[str, Any]],
    v41_structural: bool,
    excluded_selectors: frozenset[str],
) -> None:
    from mindie_agent.sim.compose.bindings import operator_selection_summary
    from mindie_agent.sim.compose.operator_defaults import (
        DECLARATION_PHASE,
        apply_compose_v41_a5_defaults,
    )
    runtime_meta = dict(runtime_dict.get("metadata") or {})
    kernels = dict(runtime_dict.get("kernels") or {})
    lowerings = dict(kernels.get("lowerings") or {})
    notes.extend(apply_compose_v41_a5_defaults(
        model_dict=model_dict, lowerings=lowerings, backend=hardware_backend,
        arch=_arch_key(sku), layer_plans=model_spec.layer_plans,
        activation_dtype=model_spec.activation_dtype, tp=axes["tp"], cp=axes["dcp"],
        runtime_metadata=runtime_meta, structural_v41=v41_structural,
    ))
    if excluded_selectors:
        lowerings = {k: v for k, v in lowerings.items() if k not in excluded_selectors}
    if lowerings:
        kernels["lowerings"] = lowerings
        runtime_dict["kernels"] = kernels
    runtime_meta["operator_selection_summary"] = operator_selection_summary(
        arch_family=_arch_key(sku), phase=DECLARATION_PHASE, notes=notes,
    )
    runtime_dict["metadata"] = runtime_meta


def _apply_stack_and_lowerings(
    runtime_dict: dict[str, Any],
    *,
    model_spec: Any,
    model_dict: dict[str, Any],
    machine: Mapping[str, Any],
    sku: str,
    hardware_backend: str,
    workload_domain: str,
    stack_id: str,
    norm_role: str | None,
    va_profile: Mapping[str, Any] | None,
    va_recommended: bool | None,
    raw_eager: bool,
    track_raw_eager: bool,
    canonical_track: str,
    runtime_stack: str | Path | Mapping[str, Any] | None,
    diffusion_options: Mapping[str, Any] | None,
    optimizations: Sequence[str],
    exclude_optimizations: Sequence[str],
    caller_explicit: frozenset[str],
    v41_structural: bool,
    axes: Mapping[str, int],
    notes: list[dict[str, Any]],
    _stack_phase: str | None,
) -> None:
    """[Cohesive-Pipeline] Apply documented profile lowerings, stack mechanisms, and compilation."""
    if diffusion_options is not None and workload_domain != "diffusion":
        raise ModelingError("diffusion_options_require_diffusion_domain")
    ascend_backend = hardware_backend == "ascend"
    prior_kernels = snapshot_kernel_keys(runtime_dict.get("kernels"))
    runtime_meta = dict(runtime_dict.get("metadata") or {})
    if workload_domain == "diffusion":
        finalize_compilation_spine(runtime_dict, raw_eager=raw_eager)
        return
    excluded_selectors: frozenset[str] = frozenset()
    excluded_passes: frozenset[str] = frozenset()
    if ascend_backend and not raw_eager:
        from mindie_agent.sim.feature_mechanisms import excluded_lowering_bindings
        excluded_selectors, excluded_passes = excluded_lowering_bindings(exclude_optimizations)

    if va_profile is not None:
        _apply_va_profile_lowerings(
            runtime_dict, runtime_meta, model_spec=model_spec, va_profile=va_profile,
            sku=sku, excluded_selectors=excluded_selectors, excluded_passes=excluded_passes,
            notes=notes, machine=machine,
        )

    mechanism_track_active = False
    if (ascend_backend and (not raw_eager or track_raw_eager)
            and (stack_id != "ideal-target" or optimizations or isinstance(runtime_stack, (Path, Mapping)))):
        from mindie_agent.sim.feature_mechanisms import (
            MechanismContext,
            apply_resolved_mechanisms,
            resolve_runtime_stack,
            resolve_stack_track,
        )
        if (track_raw_eager or va_recommended is not False
                or bool(optimizations) or canonical_track != "shipping"):
            mechanism_track_active = not raw_eager
            stack_key = _effective_stack_profile_key(runtime_stack, stack_id)
            stack_profile = resolve_runtime_stack(stack_key)
            ctx_opts: dict[str, Any] = {
                "ranks_per_node": int(machine.get("ranks_per_node", 0) or 0),
                "sp": bool(runtime_meta.get("sp", False)),
                "speculative_k": int(runtime_meta.get("draft_proposal_tokens") or 0),
                "role": norm_role or "colocated",
            }
            additional_cfg = runtime_meta.get("additional_config") or {}
            if isinstance(additional_cfg, Mapping) and additional_cfg.get("enable_fused_mc2") is not None:
                ctx_opts["enable_fused_mc2"] = additional_cfg["enable_fused_mc2"]
            for option in ("enable_flashcomm1", "enable_pcp_o_proj_weight_sharding"):
                if option in runtime_meta:
                    ctx_opts[option] = runtime_meta[option]
            if _stack_phase:
                ctx_opts["phase"] = _stack_phase
            mechanism_ctx = MechanismContext(
                model=model_spec, sku=sku, arch=_arch_key(sku),
                parallel=dict(runtime_dict["parallel"]),
                caller_explicit=caller_explicit, options=ctx_opts,
            )
            from mindie_agent.sim.stacks.vllm_ascend.profiles import extract_model_capabilities

            capabilities = extract_model_capabilities(
                model_spec, arch=mechanism_ctx.arch,
                parallel=ParallelSpec.from_mapping(runtime_dict["parallel"]),
                speculative_k=ctx_opts["speculative_k"], sp_enabled=ctx_opts["sp"],
            )
            resolved_track = resolve_stack_track(
                stack_profile, capabilities=capabilities,
                track=canonical_track,
                model_key=str(model_spec.name or ""),
                ctx=mechanism_ctx,
                optimizations=optimizations,
                exclude_optimizations=exclude_optimizations,
            )
            if not raw_eager or optimizations:
                apply_resolved_mechanisms(runtime_dict, resolved_track, mechanism_ctx)
            runtime_meta = dict(runtime_dict.get("metadata") or {})
            runtime_meta["feature_track_report"] = resolved_track
            runtime_dict["metadata"] = runtime_meta

    if ascend_backend and not raw_eager:
        _apply_stack_operator_defaults(
            runtime_dict, model_dict=model_dict, model_spec=model_spec, sku=sku,
            hardware_backend=hardware_backend, axes=axes, notes=notes,
            v41_structural=v41_structural, excluded_selectors=excluded_selectors,
        )

    if ascend_backend and not raw_eager and (va_recommended is not False or mechanism_track_active):
        from mindie_agent.sim.feature_mechanisms import ensure_norm_quant_domain
        kernels = dict(runtime_dict.get("kernels") or {})
        if any(plan.ffn == "moe" for plan in model_spec.layer_plans):
            kernels.setdefault("moe_gating", {"implementation": "vllm_ascend_cann_gating"})
        pool_capacity = max((plan.index_kpool for plan in model_spec.layer_plans), default=1)
        if pool_capacity > 1:
            model_dict.setdefault("metadata", {})["native_keypool_caller"] = {"tail_capacity": pool_capacity}
        if "norm_quant" in tuple(runtime_dict.get("lowering_passes") or ()):
            kernels = filter_fp4_norm_quant_domain(ensure_norm_quant_domain(kernels), model_spec.quant)
        if kernels:
            runtime_dict["kernels"] = kernels

    _finalize_stack_runtime_policy(
        runtime_dict,
        ascend_backend=ascend_backend, raw_eager=raw_eager,
        va_recommended=va_recommended, mechanism_track_active=mechanism_track_active,
        sku=sku, model_spec=model_spec, axes=axes, norm_role=norm_role,
        prior_kernels=prior_kernels,
    )


def _finalize_composed_case(
    case_dict: dict[str, Any], adapter, checkpoint,
    *,
    hardware_derivation: Mapping[str, Any] | None,
    aic_count: int | None,
    aiv_count: int | None,
    memory_bytes: int | None,
    hbm_peak_bytes_per_s: float | None,
    hbm_efficiency: Any,
    mte2_ceiling_bytes_per_s: float | None,
    mte2_efficiency: Any,
) -> dict[str, Any]:
    derivation = dict(hardware_derivation or {})
    for key, value in (
        ("aic_count", aic_count), ("aiv_count", aiv_count),
        ("memory_bytes", memory_bytes), ("hbm_peak_bytes_per_s", hbm_peak_bytes_per_s),
        ("hbm_efficiency", hbm_efficiency),
        ("mte2_ceiling_bytes_per_s", mte2_ceiling_bytes_per_s),
        ("mte2_efficiency", mte2_efficiency),
    ):
        if value is None:
            continue
        if key in derivation and derivation[key] != value:
            raise ModelingError(f"hardware_derivation_conflict:{key}")
        derivation[key] = value
    if derivation:
        from mindie_agent.sim.hardware_derivation import derived_machine
        parsed = decode_case(case_dict)
        derived = derived_machine(parsed.machine, derivation)
        case_dict["machine"] = _to_jsonable(derived)
    single_spine_meta = case_dict["runtime"]["metadata"]["single_spine"]
    scenario, quant, lowering = _bind_case_contracts(decode_case(case_dict), single_spine_meta, adapter, checkpoint)
    sync_case_lowerings_from_plan(case_dict, lowering)
    if quant.index_cache_abi:
        from mindie_agent.sim.schema.stack import validate_index_cache_page_geometry

        rt_meta = case_dict["runtime"].setdefault("metadata", {})
        is_vllm_ascend = str(single_spine_meta.get("stack_id") or "") == "vllm-ascend"
        require_v1 = is_vllm_ascend and not bool(rt_meta.get("raw_eager", False))
        layer_geom: dict[str, dict[str, int]] = {}
        for idx_abi in quant.index_cache_abi:
            kern_blk = idx_abi.effective_kernel_block_size
            mgr_blk = idx_abi.kv_block_size
            pages = validate_index_cache_page_geometry(
                mgr_blk,
                kern_blk,
                require_v1_bounds=(require_v1 and int(idx_abi.pooling_ratio or 1) == 1),
            )
            layer_geom[f"{idx_abi.scope}:{idx_abi.native_layer}"] = {
                "manager_block_size": mgr_blk,
                "kernel_block_size": kern_blk,
                "pages_per_manager_block": pages,
            }
        first_abi = quant.index_cache_abi[0]
        rt_meta["index_cache_page_geometry"] = {
            "manager_block_size": first_abi.kv_block_size,
            "default_kernel_block_size": first_abi.effective_kernel_block_size,
            "pages_per_manager_block": first_abi.pages_per_manager_block,
            "layers": layer_geom,
        }
    register_composed_contracts(quant_plan=quant, lowering_plan=lowering, scenario_contract=scenario)
    case_dict["runtime"]["metadata"]["single_spine"] = summarize_single_spine_metadata(
        **single_spine_meta, deployment_mode_origin="api_argument", checkpoint_map=checkpoint,
        quant_plan=quant, lowering_plan=lowering, scenario_contract=scenario,
    )
    return case_dict


def _runtime_rank_table(
    machine: Mapping[str, Any], *, dp: int, tp: int, pp: int, pcp: int, ep: int,
) -> list[list[int]]:
    """Build stage-major EP groups from replica-major rank placement."""
    rank_table = []
    for stage in range(pp):
        stage_ranks = []
        for replica in range(dp):
            for context_copy in range(pcp):
                start = ((replica * pp + stage) * pcp + context_copy) * tp
                for index in range(start, start + tp):
                    rank = int(machine["dies"][index]["rank"]) if machine.get("dies") else index
                    stage_ranks.append(rank)
        rank_table.extend(stage_ranks[offset:offset + ep] for offset in range(0, len(stage_ranks), ep))
    return rank_table


def _build_runtime_dict(
    *,
    axes: Mapping[str, int],
    machine: Mapping[str, Any],
    model_spec: Any,
    policy_out: Mapping[str, Any],
    runtime_meta: dict[str, Any],
    q_proj_tp: int,
    o_proj_tp: int,
    linear_proj_tp: int,
    dcp_linear_tp: int,
    mlp_tp: int,
    shared_expert_tp: int,
    lm_head_tp: int,
    redundant_experts_per_rank: int,
    collective_startup_mode: str | None,
    matrix_compute_policy: str,
    recover_ssm: bool,
    prefix_cache_mode: str,
    prefix_read_mode: str,
    homogeneous_graph_reuse: str,
    resolved_max_seqs: int,
    resolved_max_batched: int,
    resolved_max_model_len: int,
    resolved_block_size: int,
    enable_chunked_prefill: bool,
    async_scheduling: bool,
    mtp_tokens: int,
    mtp_acceptance_length: float,
    enable_npugraph_ex: bool | None,
    enable_dbo: bool,
    pp_layer_partition: Sequence[int] | None,
    draft_max_model_len: int | None = None,
    draft_enforce_eager: bool | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Bind topology, scheduler, graph capture, and kernel declarations."""
    del draft_max_model_len, draft_enforce_eager
    tp, dp, ep, pp, pcp, dcp = (
        axes["tp"], axes["dp"], axes["ep"], axes["pp"], axes["pcp"], axes["dcp"],
    )
    graph_capture_mode = str(policy_out["graph_capture_mode"])
    runtime_dict: dict[str, Any] = {
        "parallel": {
            "dp": dp, "tp": tp, "pp": pp, "ep": ep, "cp": dcp, "dcp": dcp, "pcp": pcp,
            **({"rank_table": _runtime_rank_table(machine, dp=dp, tp=tp, pp=pp, pcp=pcp, ep=ep)}
               if pcp > 1 and ep > dp * tp and (dp * tp * pcp) % ep == 0 else {}),
            "q_proj_tp": int(q_proj_tp), "o_proj_tp": int(o_proj_tp),
            "linear_proj_tp": int(linear_proj_tp), "dcp_linear_tp": int(dcp_linear_tp),
            "mlp_tp": int(mlp_tp), "shared_expert_tp": int(shared_expert_tp),
            "lm_head_tp": int(lm_head_tp),
            "redundant_experts_per_rank": int(redundant_experts_per_rank),
        },
        "collective_startup_mode": (
            str(collective_startup_mode) if collective_startup_mode is not None
            else ("topology" if machine.get("collective_protocols") else "legacy")
        ),
        "matrix_compute_policy": str(matrix_compute_policy),
        "recover_ssm": bool(recover_ssm) if recover_ssm is not None else False,
        "prefix_cache_mode": str(prefix_cache_mode),
        "prefix_read_mode": str(prefix_read_mode),
        "homogeneous_graph_reuse": str(homogeneous_graph_reuse),
        "max_num_seqs": resolved_max_seqs,
        "max_num_batched_tokens": resolved_max_batched,
        "max_model_len": resolved_max_model_len,
        "kv_block_size": int(resolved_block_size),
        "enable_chunked_prefill": bool(enable_chunked_prefill),
        "async_scheduling": bool(async_scheduling),
        "graph_mode": graph_capture_mode,
        "graph_capture_mode": graph_capture_mode,
        "enable_torch_compile": bool(policy_out["enable_torch_compile"]),
        "mtp_acceptance_length": float(mtp_acceptance_length),
        "metadata": runtime_meta,
    }
    for flag_name, flag_val in (
        ("enable_npugraph_ex", enable_npugraph_ex),
    ):
        if flag_val is not None:
            runtime_dict[flag_name] = bool(flag_val)
    if policy_out["mso"]:
        runtime_dict["multistream_overlap_shared_expert"] = True
    if policy_out["engram_offload"]:
        runtime_dict["engram_cpu_offload"] = True
    if enable_dbo:
        runtime_dict["enable_dbo"] = True
    if graph_capture_mode == "full":
        runtime_dict["graph_capture_keys"] = capture_keys(resolved_max_seqs, mtp_tokens)
    elif graph_capture_mode == "piecewise":
        runtime_dict["piecewise_capture_keys"] = sorted(
            {*PIECEWISE_CAPTURE_BASE_KEYS, resolved_max_batched}
        )
    if pp_layer_partition is not None:
        runtime_dict["pp_layer_partition"] = [int(x) for x in pp_layer_partition]
    elif pp > 1 and model_spec.layers % pp != 0:
        hi = (model_spec.layers + pp - 1) // pp
        if hi * (pp - 1) < model_spec.layers:
            runtime_dict["pp_layer_partition"] = [hi] * (pp - 1) + [model_spec.layers - hi * (pp - 1)]
        else:
            runtime_dict["pp_layer_partition"] = [
                model_spec.layers // pp + (1 if i < model_spec.layers % pp else 0)
                for i in range(pp)
            ]
    if policy_out["sp"]:
        dense_tp = ep == 1 and not any(layer.ffn == "moe" for layer in model_spec.layer_plans)
        if pcp < 1 or pp < 1 or tp <= 1 or (not dense_tp and (ep < tp or ep % tp)):
            raise ModelingError(f"sequence_parallel_invalid_topology:tp={tp},ep={ep},pp={pp},pcp={pcp}")
        validate_right_padded_sequence_parallel(model_spec)
        runtime_dict["kernels"] = {"sequence_parallel": right_padded_sequence_parallel()}
    return runtime_dict


def _resolve_mtp_policy(
    *,
    mtp_proposal_tokens: int | None,
    mtp_acceptance_length: float | None,
    raw_eager: bool,
    production: bool,
    va_profile: Mapping[str, Any] | None,
    model_spec: Any,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    require_scenario: bool,
    model_limit: int,
    max_model_len: int | None,
) -> tuple[int, float, str]:
    """Resolve Domain-2 MTP proposal width & acceptance length (opt-out with 0)."""
    if mtp_proposal_tokens is not None:
        tokens = int(mtp_proposal_tokens)
        if tokens < 0:
            raise ModelingError(f"invalid_mtp_proposal_tokens:{tokens}")
        accept = (
            float(mtp_acceptance_length)
            if mtp_acceptance_length is not None
            else DEFAULT_MTP_ACCEPT
        )
        return tokens, accept, "explicit"
    if raw_eager:
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "raw_eager"
    scenario_declared = prompt_tokens is not None and output_tokens is not None
    if not (production and va_profile is not None and scenario_declared):
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "structure_probe"
    out_toks = int(output_tokens)
    if out_toks <= 1:
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "prefill_only"
    prof_mtp = int(va_profile.get("mtp_proposal_tokens", 0) or 0)
    if prof_mtp <= 0:
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "profile_none"
    has_slo = ttft_slo_ms is not None or tpot_slo_ms is not None or require_scenario
    if not has_slo and out_toks <= prof_mtp:
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "short_output"
    aux = getattr(model_spec, "auxiliary", None)
    if aux is not None and getattr(aux, "standalone_draft", False):
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "no_structural_draft"
    probe_spec = ensure_native_mla_draft(model_spec, prof_mtp)
    probe_aux = getattr(probe_spec, "auxiliary", None)
    has_draft = bool(
        probe_aux is not None
        and (getattr(probe_aux, "mtp", None) is not None
             or getattr(probe_aux, "dspark", None) is not None)
    )
    if not has_draft:
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "no_structural_draft"
    needed = int(prompt_tokens) + out_toks
    if (model_limit > 0 and needed > model_limit) or (max_model_len is not None and needed > int(max_model_len)):
        return DEFAULT_MTP_TOKENS, DEFAULT_MTP_ACCEPT, "max_len_bounded"
    accept = (
        float(mtp_acceptance_length)
        if mtp_acceptance_length is not None
        else sum(DEFAULT_SPECULATIVE_ACCEPT_RATE ** width for width in range(prof_mtp + 1))
    )
    return prof_mtp, accept, "profile"


def _curated_ckpt_safe_for_auto_profile(
    ckpt_qspec: Any, hw_family: str, model_spec: Any,
) -> bool:
    """Return True when a curated checkpoint matches the hardware generation's native ISA."""
    if ckpt_qspec is None:
        return False
    from dataclasses import replace as _replace_q

    from mindie_agent.sim.compose.inputs import _collect_quant_formats, _qspec_weight_formats

    probe_spec = _replace_q(model_spec, quant=ckpt_qspec, kv_dtype=str(ckpt_qspec.kv_dtype))
    all_fmts = set(_collect_quant_formats(probe_spec))
    weight_fmts = _qspec_weight_formats(ckpt_qspec)
    has_fp8_or_fp4 = any(("fp8" in f or "fp4" in f or "mxfp" in f) for f in all_fmts)
    has_int_weight = bool(weight_fmts & {"int8", "int4"})
    if hw_family == "a5":
        return has_fp8_or_fp4 and not has_int_weight
    if hw_family in {"a2", "a3"}:
        primary_wf = str(ckpt_qspec.weight_format or "").strip().lower()
        return (not has_fp8_or_fp4) and primary_wf != "int4"
    return False


def _resolve_production_profile_quant(
    *,
    model_spec: Any,
    sku: str,
    hw_family: str,
    role: str | None,
    ckpt_qspec: Any,
    target_proj: str,
    is_auto_va: bool,
    explicit_quant: bool,
    checkpoint_quant_declared: bool,
    eff_quant: Any,
    used_curated_ckpt: bool,
) -> tuple[dict[str, Any], Any, bool]:
    """Compute structural production profile and decide whether curated checkpoint applies."""
    va_profile = simulation_config(
        model_spec, sku, hw_family, role=role, model=model_spec,
    )
    model_is_unquantized = (
        model_spec.quant is None
        or (
            str(model_spec.quant.weight_format or "").strip().lower() in {"", "bf16", "fp16", "fp32", "float"}
            and str(model_spec.quant.expert_weight_format or "").strip().lower() in {"", "bf16", "fp16", "fp32", "float"}
        )
    )
    ckpt_safe_auto = _curated_ckpt_safe_for_auto_profile(ckpt_qspec, hw_family, model_spec)
    use_curated_for_profile = (
        ckpt_qspec is not None
        and (
            (va_profile.get("quant") is None and model_is_unquantized and ckpt_safe_auto)
            or curated_quant_compatible_with_profile(
                ckpt_qspec, va_profile.get("quant"),
                model_spec=model_spec, mlapo=bool(va_profile.get("mlapo")),
            )
        )
    )
    can_apply_profile = (
        not explicit_quant and not is_auto_va
        and not (checkpoint_quant_declared and model_spec.quant is not None)
    )
    va_profile["quantization_action"] = (
        "curated_checkpoint_applied" if (is_auto_va and used_curated_ckpt) else
        "curated_checkpoint_applied" if (can_apply_profile and use_curated_for_profile) else
        "stack_default_quant_projection" if (is_auto_va and target_proj) else
        "explicit_quant_preserved" if explicit_quant else
        "checkpoint_quant_preserved" if (checkpoint_quant_declared and model_spec.quant is not None) else
        "documented_alternative_applied" if va_profile.get("quant") is not None else
        "no_profile_override"
    )
    va_profile.setdefault("graph_capture_mode", None)
    if can_apply_profile:
        if use_curated_for_profile:
            return va_profile, ckpt_qspec, True
        return va_profile, va_profile.get("quant"), used_curated_ckpt
    return va_profile, eff_quant, used_curated_ckpt


def _prepare_composed_model(
    *,
    model: str | Path | Mapping[str, Any],
    sku: str,
    hardware_backend: str,
    machine: Mapping[str, Any],
    production: bool,
    runtime_stack: str | Path | Mapping[str, Any] | None,
    quant: str | Mapping[str, Any] | None,
    kv_cache_dtype: str | None,
    indexer_kv_dtype: str | None,
    layers: int | None,
    n_routed_experts: int | None,
    num_experts_per_tok: int | None,
    promote_dense_to_moe: bool,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS_FOR_QUANT,
    role: str | None = None,
) -> tuple[Any, int, dict[str, Any] | None, bool, str, str, Any, Any, str]:
    hw_family = _arch_key(sku)
    model_spec = _resolve_model_spec(model, hw_family=hw_family)
    model_limit = _resolve_max_position_embeddings(model, model_spec)
    workload_domain = infer_workload_domain(model_spec)
    work_unit_kind = default_work_unit_for_domain(workload_domain)
    hw_selector = (
        str(machine.get("architecture") or _arch_key(sku) or sku)
        if hardware_backend == "ascend" else hardware_backend
    )
    adapter = resolve_stack_for_scenario(
        requested_stack=runtime_stack,
        workload_domain=workload_domain,
        work_unit=work_unit_kind,
        hardware_family=hw_selector,
    )
    hw_obj = parse_hardware(machine)
    checkpoint_map, ckpt_qspec, target_proj, auto_kv, auto_idx = resolve_checkpoint_quant_map(
        model,
        model_spec,
        sku=sku,
        hardware_obj=hw_obj,
        adapter=adapter,
        quant=quant,
        context_tokens=int(context_tokens),
    )

    is_auto_va = isinstance(quant, str) and quant.strip().lower() in {"auto_va", "auto"}
    explicit_quant = quant is not None and not is_auto_va
    spec_meta = dict(getattr(model_spec, "metadata", ()) or ())
    checkpoint_quant_declared = bool(spec_meta.get("checkpoint_quant_declared"))
    va_profile: dict[str, Any] | None = None
    eff_quant: Any = quant
    used_curated_ckpt = False
    if is_auto_va:
        eff_quant = ckpt_qspec if ckpt_qspec is not None else (target_proj or None)
        used_curated_ckpt = ckpt_qspec is not None
    if production and workload_domain != "diffusion" and adapter.capabilities().stack_id != "raw-eager":
        va_profile, eff_quant, used_curated_ckpt = _resolve_production_profile_quant(
            model_spec=model_spec, sku=sku, hw_family=hw_family, role=role,
            ckpt_qspec=ckpt_qspec, target_proj=target_proj,
            is_auto_va=is_auto_va, explicit_quant=explicit_quant,
            checkpoint_quant_declared=checkpoint_quant_declared,
            eff_quant=eff_quant, used_curated_ckpt=used_curated_ckpt,
        )
    if (
        hw_family in {"a2", "a3"}
        and eff_quant is not None
        and not isinstance(eff_quant, (str, Mapping))
        and model_spec.quant is not None
        and "fp8" in str(model_spec.quant.index_dtype or "").lower()
    ):
        from dataclasses import replace as _replace_q
        model_spec = _replace_q(
            model_spec,
            quant=_replace_q(model_spec.quant, index_dtype="bf16", index_scale_dtype="none"),
        )
    model_spec = _apply_quant_override(model_spec, eff_quant, machine)
    if (
        quant is None
        and not is_auto_va
        and not used_curated_ckpt
        and not checkpoint_quant_declared
        and (
            eff_quant is not None
            or (
                ckpt_qspec is not None
                and checkpoint_map.provenance.origin == "verified_checkpoint_descriptor"
                and not isinstance(model, Path)
            )
        )
    ):
        checkpoint_map = synthetic_checkpoint_quant_map(
            model_spec,
            canon=str(model_spec.name),
            native_dtype=checkpoint_map.native_float_dtype,
        )
    resolved_kv_dtype, resolved_idx_dtype = kv_cache_dtype, indexer_kv_dtype
    if is_auto_va:
        if resolved_kv_dtype is None and auto_kv:
            resolved_kv_dtype = str(auto_kv)
        if resolved_idx_dtype is None and auto_idx:
            resolved_idx_dtype = str(auto_idx)
    explicit_kv_in_quant = isinstance(quant, Mapping) and bool(quant.get("kv_dtype"))
    explicit_idx_in_quant = isinstance(quant, Mapping) and bool(quant.get("index_dtype"))
    unquantized_override = (
        explicit_quant and isinstance(quant, str)
        and quant.strip().lower() in {"bf16", "bfloat16", "fp16", "float16", "fp32"}
    )
    if (production and va_profile is not None
            and not unquantized_override
            and not is_auto_va
            and not (checkpoint_quant_declared and not explicit_quant)):
        prof_flags = dict(va_profile.get("tutorial_flags") or {})
        if resolved_kv_dtype is None and not explicit_kv_in_quant and prof_flags.get("kv_cache_dtype"):
            resolved_kv_dtype = str(prof_flags["kv_cache_dtype"])
        if resolved_idx_dtype is None and not explicit_idx_in_quant and prof_flags.get("indexer_kv_dtype"):
            resolved_idx_dtype = str(prof_flags["indexer_kv_dtype"])
    model_spec = _apply_cache_dtype_overrides(
        model_spec, kv_cache_dtype=resolved_kv_dtype, indexer_kv_dtype=resolved_idx_dtype,
    )
    from mindie_agent.sim.compose.operator_defaults import structural_v41_latent_mqa
    v41_structural = structural_v41_latent_mqa(model_spec.layer_plans)
    model_spec = _apply_structural_overrides(
        model_spec, layers=layers, n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok, promote_dense_to_moe=promote_dense_to_moe,
    )
    return (
        model_spec, model_limit, va_profile, v41_structural,
        workload_domain, work_unit_kind, adapter, checkpoint_map, target_proj,
    )


_AUTO_DEPLOYMENT_SOLVER: Callable[..., dict[str, Any]] | None = None


def register_auto_deployment_solver(solver: Callable[..., dict[str, Any]]) -> None:
    """Register the L5b deployment solver invoked by auto-mode ``compose_case``."""
    global _AUTO_DEPLOYMENT_SOLVER
    _AUTO_DEPLOYMENT_SOLVER = solver


def _compose_auto_deployment(
    model, hardware, axes, *, num_devices, prompt_tokens, output_tokens,
    ttft_slo_ms, tpot_slo_ms, deployment, role=None, **options,
):
    solver = _AUTO_DEPLOYMENT_SOLVER
    if solver is None:
        raise ModelingError("auto_deployment_solver_unregistered")

    eff_dep = deployment if deployment is not None else role
    validated_dep = validate_deployment_mode(eff_dep)
    direct_keys = set(_COMPOSE_OPTION_GROUPS["auto"])
    direct_opts = {k: v for k, v in options.items() if k in direct_keys}
    extra_opts = {k: v for k, v in options.items() if k not in direct_keys and v is not None}
    solved = solver(
        model=model, hardware=hardware, num_devices=int(num_devices),
        prompt_tokens=int(prompt_tokens), output_tokens=int(output_tokens),
        ttft_sla_ms=(None if ttft_slo_ms is None else float(ttft_slo_ms)),
        tpot_sla_ms=(None if tpot_slo_ms is None else float(tpot_slo_ms)),
        allow_unconstrained_ttft=(ttft_slo_ms is None),
        deployment_mode=validated_dep, pinned_parallel=axes,
        compose_overrides=extra_opts or None,
        **direct_opts,
    )
    if not solved.get("feasible") or solved.get("recommended_case") is None:
        raise ModelingError(
            f"auto_deployment_infeasible:{model}:{hardware}:devices={num_devices}:tpot={tpot_slo_ms}"
        )
    winner_case = deepcopy(solved["recommended_case"])
    winner_case.setdefault("runtime", {}).setdefault("metadata", {})["optimal_deployment"] = {
        k: v for k, v in solved.items() if k not in {"recommended_case", "prefill_case", "decode_case"}
    }
    return winner_case


def _attach_stack_draft(model, method: str, hw_family: str, tp: int, proposals: int):
    from mindie_agent.sim.catalog.draft_spec import draft_compatible_with_spec_method
    from mindie_agent.sim.stacks.vllm_ascend.speculative import (
        attach_speculative_companion,
        list_speculative_companions,
        resolve_speculative_companion,
    )

    aux = model.auxiliary
    if aux and any(draft_compatible_with_spec_method(draft, method)
                   for draft in (aux.mtp, aux.dspark) if draft is not None):
        return model
    if method not in {companion.method for companion in list_speculative_companions(model.name)}:
        return model
    selected = resolve_speculative_companion(
        model.name, method=method, hw_family=hw_family,
        target_tp=tp, target_kv_dtype=model.quant.kv_dtype,
        num_speculative_tokens=proposals,
    )
    return attach_speculative_companion(model, selected)


def _prepare_spec_and_block_size(
    model_spec: Any, *, canonical_track: str, mtp_tokens: int,
    allow_synthetic_gqa_draft: bool, spec_method_norm: str | None,
    block_size: int | None, va_profile: Mapping[str, Any] | None, tp: int,
    stack_id: str = "", hw_family: str = "",
) -> tuple[Any, int]:
    from mindie_agent.sim.schema.stack import align_manager_block_size
    from mindie_agent.sim.stacks.vllm_ascend.quant_policy import (
        VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE,
        resolve_vllm_ascend_index_kernel_block_size,
    )

    optimization_mode = "modeling" if canonical_track == "target" else "simulation"
    allow_gqa_draft = bool(allow_synthetic_gqa_draft)
    if allow_gqa_draft and optimization_mode != "modeling":
        raise ModelingError(
            "simulation_mode_forbids_synthetic_gqa_draft:"
            "actual_deployment_requires_real_speculative_checkpoint"
        )
    if mtp_tokens > 0:
        if stack_id == "vllm-ascend" and spec_method_norm in {"eagle", "eagle3", "dflash"}:
            model_spec = _attach_stack_draft(model_spec, spec_method_norm, hw_family, tp, mtp_tokens)
        model_spec = prepare_speculation(
            model_spec, mtp_tokens,
            allow_synthetic_gqa=allow_gqa_draft,
            spec_method=spec_method_norm,
        )
    is_paired_sfa = dict(model_spec.metadata).get("cache_allocator") == "paired_sfa"
    if block_size is not None:
        explicit_blk = int(block_size)
        if stack_id == "vllm-ascend" or (is_paired_sfa and stack_id != "raw-eager"):
            resolve_vllm_ascend_index_kernel_block_size(
                model_spec, kv_block_size=explicit_blk, require_v1_bounds=True,
            )
        return model_spec, explicit_blk
    resolved_block_size = int((va_profile or {}).get("kv_block_size") or DEFAULT_BLOCK_SIZE)
    if is_paired_sfa:
        from mindie_agent.sim.catalog.paired_sfa import minimum_block_size

        idx_kblock = VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE
        aligned_min = minimum_block_size(
            model_spec,
            tp=tp,
            proposals=mtp_tokens,
            kernel_block_size=idx_kblock,
            base_block_size=resolved_block_size,
        )
        resolved_block_size = (
            aligned_min
            if aligned_min > 0
            else align_manager_block_size(0, idx_kblock, base_block_size=resolved_block_size)
        )
    return model_spec, resolved_block_size


def _compose_explicit_case(
    model, hardware, axes, norm_role, *, graph_capture_mode, raw_eager, feature_track,
    va_recommended, machine_options, model_options, mtp_options, scenario_options,
    policy_options, runtime_options, cp_options, stack_options, moe_comm_mode,
    block_size, allow_synthetic_gqa_draft,
):
    resolved_axes = {k: int(v) for k, v in axes.items() if v is not None}
    if graph_capture_mode is not None and graph_capture_mode not in {
        "none", "piecewise", "full", "full_decode_only", "full_and_piecewise",
    }:
        raise ModelingError(f"invalid_graph_capture_mode:{graph_capture_mode}")

    sku, hardware_backend, machine = _materialize_machine(
        hardware,
        required_devices=resolved_axes["dp"] * resolved_axes["tp"] * resolved_axes["pp"] * resolved_axes["pcp"],
        **machine_options,
    )
    ascend_backend = hardware_backend == "ascend"
    from mindie_agent.sim.feature_mechanisms import normalize_feature_track
    canonical_track = normalize_feature_track(feature_track) if ascend_backend else "shipping"
    track_raw_eager = canonical_track == "eager"
    if track_raw_eager:
        raw_eager = True
    if raw_eager and va_recommended:
        raise ModelingError("raw_eager_conflicts_with_explicit_fusion")
    production = ascend_backend and va_recommended is not False and not raw_eager

    (
        model_spec, model_limit, va_profile, v41_structural,
        workload_domain, work_unit_kind, adapter, checkpoint_map, target_proj,
    ) = _prepare_composed_model(
        model=model, sku=sku, hardware_backend=hardware_backend, machine=machine,
        production=production, runtime_stack=stack_options["runtime_stack"],
        context_tokens=int(scenario_options.get("prompt_tokens") or DEFAULT_CONTEXT_TOKENS_FOR_QUANT),
        role=norm_role, **model_options,
    )
    validate_expert_partition(model_spec, resolved_axes["ep"])
    stack_id = adapter.capabilities().stack_id
    if stack_id == "raw-eager" and not raw_eager:
        raw_eager = True
        canonical_track = "eager"
        track_raw_eager = True
        production = False
    if workload_domain == "diffusion":
        production = False
    raw_spec_method = mtp_options.get("spec_method")
    spec_method_norm = str(raw_spec_method).strip().lower() if raw_spec_method else None
    mtp_tokens, resolved_mtp_accept, mtp_source = _resolve_mtp_policy(
        raw_eager=raw_eager, production=production, va_profile=va_profile,
        model_spec=model_spec, model_limit=model_limit,
        prompt_tokens=scenario_options["prompt_tokens"],
        output_tokens=scenario_options["output_tokens"],
        ttft_slo_ms=scenario_options["ttft_slo_ms"],
        tpot_slo_ms=scenario_options["tpot_slo_ms"],
        require_scenario=scenario_options["require_scenario"],
        max_model_len=scenario_options["max_model_len"],
        mtp_proposal_tokens=mtp_options["mtp_proposal_tokens"],
        mtp_acceptance_length=mtp_options["mtp_acceptance_length"],
    )
    model_spec, resolved_block_size = _prepare_spec_and_block_size(
        model_spec, canonical_track=canonical_track, mtp_tokens=mtp_tokens,
        allow_synthetic_gqa_draft=allow_synthetic_gqa_draft,
        spec_method_norm=spec_method_norm, block_size=block_size,
        va_profile=va_profile, tp=resolved_axes["tp"], stack_id=stack_id, hw_family=_arch_key(sku),
    )

    notes: list[dict[str, Any]] = []
    exclude_set = frozenset(
        str(x).strip() for x in stack_options["exclude_optimizations"] if str(x).strip()
    )
    policy_out = _resolve_domain2_policy(
        sku=sku, hardware_backend=hardware_backend, production=production,
        va_recommended=va_recommended, raw_eager=raw_eager,
        va_profile=va_profile, model_spec=model_spec, axes=resolved_axes,
        graph_capture_mode=graph_capture_mode,
        mtp_tokens=mtp_tokens, mtp_source=mtp_source,
        exclude_set=exclude_set, notes=notes, canonical_track=canonical_track,
        norm_role=norm_role,
        **policy_options,
    )

    is_zero_neural_spec = bool(spec_method_norm and spec_method_norm in ZERO_NEURAL_DRAFT_METHODS)
    if not is_zero_neural_spec:
        model_spec = ensure_native_mla_draft(model_spec, mtp_tokens)
    if mtp_tokens > 0:
        if not is_zero_neural_spec:
            aux = model_spec.auxiliary
            if getattr(aux, "mtp", None) is None and getattr(aux, "dspark", None) is None:
                raise ModelingError("draft_structure_required_for_mtp_proposal_tokens")
        if not (1.0 <= float(resolved_mtp_accept) <= float(1 + mtp_tokens)):
            raise ModelingError("invalid_mtp_acceptance_length")

    (requests, slo_dict, resolved_max_model_len,
     resolved_max_seqs, resolved_max_batched, scenario_declared) = _resolve_scenario_and_slo(
        model_limit=model_limit, mtp_tokens=mtp_tokens, role=norm_role, **scenario_options,
    )

    single_spine_rt_opts = {
        **runtime_options, **cp_options, "max_num_batched_tokens": int(resolved_max_batched),
    }
    if spec_method_norm:
        single_spine_rt_opts["spec_method"] = spec_method_norm
    single_spine_policy_opts = {
        **policy_options,
        "sp": bool(policy_out["sp"]),
        "graph_capture_mode": str(policy_out["graph_capture_mode"]),
    }
    resolved_opts, eff_mtp_tokens, single_spine_meta = (
        _prepare_stack_binding(
            adapter=adapter, model_spec=model_spec, checkpoint_map=checkpoint_map,
            target_quant_projection=target_proj, machine=machine, axes=resolved_axes,
            workload_domain=workload_domain, work_unit_kind=work_unit_kind,
            canonical_track=canonical_track, raw_eager=raw_eager, norm_role=norm_role,
            mtp_tokens=mtp_tokens,
            mtp_acceptance_length=(
                resolved_mtp_accept if mtp_options.get("mtp_acceptance_length") is not None else None
            ),
            resolved_max_seqs=resolved_max_seqs,
            resolved_block_size=resolved_block_size, model_options=model_options,
            policy_options=single_spine_policy_opts, runtime_options=single_spine_rt_opts,
            scenario_options=scenario_options, stack_options=stack_options,
        )
    )
    eff_stack_opts = dict(resolved_opts.effective_mechanisms)
    effective_runtime_options = dict(runtime_options)
    if (
        effective_runtime_options.get("recover_ssm") is None
        and workload_domain != "diffusion"
        and not raw_eager
        and bool(eff_stack_opts.get("recoverssm_enabled", False))
    ):
        effective_runtime_options["recover_ssm"] = True

    model_spec = _tier4_router_spec(model_spec, sku, raw_eager=raw_eager)
    if ascend_backend and _arch_key(sku) == "a5" and workload_domain != "diffusion":
        from mindie_agent.sim.compose.operator_defaults import resolve_packed_indexed_mla_cache
        model_spec = resolve_packed_indexed_mla_cache(model_spec)
    model_dict = _to_jsonable(model_spec)
    model_dict["n_routed_experts"] = int(model_spec.num_experts)
    model_dict["num_experts_per_tok"] = int(model_spec.top_k)

    eff_mtp_accept = min(resolved_mtp_accept, 1 + eff_mtp_tokens) if eff_mtp_tokens else resolved_mtp_accept
    return _assemble_composed_case(
        model_spec, model_dict, machine, requests, slo_dict,
        resolved_axes=resolved_axes, sku=sku, hardware_backend=hardware_backend,
        ascend_backend=ascend_backend, workload_domain=workload_domain,
        stack_id=stack_id, single_spine_meta=single_spine_meta,
        norm_role=norm_role, scenario_declared=scenario_declared,
        policy_out=policy_out, raw_eager=raw_eager, moe_comm_mode=moe_comm_mode,
        mtp_tokens=eff_mtp_tokens, resolved_mtp_accept=eff_mtp_accept,
        resolved_max_seqs=resolved_max_seqs, resolved_max_batched=resolved_max_batched,
        resolved_max_model_len=resolved_max_model_len, resolved_block_size=resolved_block_size,
        graph_capture_mode=graph_capture_mode, canonical_track=canonical_track,
        track_raw_eager=track_raw_eager, va_profile=va_profile, va_recommended=va_recommended,
        v41_structural=v41_structural, notes=notes, policy_options=policy_options,
        runtime_options=effective_runtime_options,
        recover_ssm_explicit=(runtime_options["recover_ssm"] is not None),
        cp_options=cp_options, stack_options=stack_options,
    ), adapter, checkpoint_map


def _assemble_composed_case(
    model_spec, model_dict, machine, requests, slo_dict, *,
    resolved_axes, sku, hardware_backend, ascend_backend, workload_domain,
    stack_id, single_spine_meta, norm_role, scenario_declared,
    policy_out, raw_eager, moe_comm_mode, mtp_tokens, resolved_mtp_accept,
    resolved_max_seqs, resolved_max_batched, resolved_max_model_len, resolved_block_size,
    graph_capture_mode, canonical_track, track_raw_eager, va_profile, va_recommended,
    v41_structural, notes, policy_options, runtime_options, recover_ssm_explicit,
    cp_options, stack_options,
):
    runtime_meta: dict[str, Any] = {
        "sp": bool(policy_out["sp"]),
        "moe_dispatch_quantization": "routed_expert",
        "scenario_declared": bool(scenario_declared),
        "stack_id": stack_id,
        "workload_domain": workload_domain,
        "single_spine": single_spine_meta,
        **({"deployment_role": norm_role} if norm_role else {}),
        **({"raw_eager": True} if raw_eager else {}),
        "execution_policy": dict(policy_out["execution_policy"]),
    }
    if ascend_backend:
        runtime_meta.setdefault("arch_family", _arch_key(sku).upper())
    if policy_out["engram_offload"]:
        machine, host_rates = bind_sku_host_dma_rates(machine)
        runtime_meta["execution_policy"]["host_dma_sources"] = {
            "h2d": host_rates["h2d_source"],
            "host_memory": host_rates["host_memory_source"],
        }
    if policy_out.get("moe_route"):
        runtime_meta["moe_route"] = deepcopy(policy_out["moe_route"])
    if policy_out.get("shipping_collective_policy"):
        runtime_meta["shipping_collective_policy"] = deepcopy(policy_out["shipping_collective_policy"])
    if policy_out["mso"]:
        runtime_meta["multistream_overlap_shared_expert"] = True
    if moe_comm_mode is not None:
        runtime_meta["moe_comm_mode"] = str(moe_comm_mode)
    if mtp_tokens > 0:
        mtp_draft = getattr(model_spec.auxiliary, "mtp", None)
        dspark_draft = getattr(model_spec.auxiliary, "dspark", None)
        sp_req_opts = (single_spine_meta.get("contract_inputs") or {}).get("requested_options") or {}
        eff_spec_method = str(sp_req_opts.get("spec_method") or "").strip().lower()
        if eff_spec_method:
            runtime_meta["spec_method"] = eff_spec_method
        if mtp_draft is not None or dspark_draft is not None:
            runtime_meta["draft_mode"] = "mtp" if mtp_draft is not None else "dspark"
        elif eff_spec_method in ZERO_NEURAL_DRAFT_METHODS:
            runtime_meta["draft_mode"] = eff_spec_method
        if bool(getattr(mtp_draft, "is_synthetic", False)):
            runtime_meta["allow_synthetic_gqa_draft"] = True
        runtime_meta["draft_proposal_tokens"] = mtp_tokens
    if runtime_options.get("draft_max_model_len") is not None:
        raw_dml = runtime_options["draft_max_model_len"]
        if isinstance(raw_dml, bool) or not isinstance(raw_dml, int) or raw_dml < 1:
            raise ModelingError(f"invalid_draft_max_model_len:{raw_dml!r}")
        draft_aux = getattr(model_spec, "auxiliary", None)
        draft_spec = (
            getattr(draft_aux, "mtp", None) or getattr(draft_aux, "dspark", None)
            if draft_aux is not None else None
        )
        draft_limit = int(getattr(draft_spec, "max_position_embeddings", 0) or 0)
        if draft_limit > 0 and raw_dml > draft_limit:
            raise ModelingError(
                f"draft_max_model_len_exceeds_draft_max_position_embeddings:{raw_dml}>{draft_limit}"
            )
        runtime_meta["draft_max_model_len"] = int(raw_dml)
    if runtime_options.get("draft_enforce_eager") is not None:
        runtime_meta["draft_enforce_eager"] = bool(runtime_options["draft_enforce_eager"])
    if policy_out["enable_shared_expert_dp"]:
        runtime_meta["enable_shared_expert_dp"] = True

    _apply_cp_and_tutorial_flags(
        runtime_meta,
        model_spec=model_spec,
        parallel_dict={
            "dp": resolved_axes["dp"], "tp": resolved_axes["tp"], "pp": resolved_axes["pp"],
            "ep": resolved_axes["ep"], "cp": resolved_axes["dcp"], "dcp": resolved_axes["dcp"],
            "pcp": resolved_axes["pcp"],
            "q_proj_tp": int(runtime_options["q_proj_tp"]), "o_proj_tp": int(runtime_options["o_proj_tp"]),
            "linear_proj_tp": int(runtime_options["linear_proj_tp"]), "dcp_linear_tp": int(runtime_options["dcp_linear_tp"]),
            "mlp_tp": int(runtime_options["mlp_tp"]), "shared_expert_tp": int(runtime_options["shared_expert_tp"]),
            "lm_head_tp": int(runtime_options["lm_head_tp"]),
            "redundant_experts_per_rank": int(runtime_options["redundant_experts_per_rank"]),
        },
        enable_flashcomm1=policy_out["enable_flashcomm1"],
        enable_fused_mc2=policy_out["enable_fused_mc2"],
        enable_prefill_mc2=policy_out["enable_prefill_mc2"],
        **cp_options,
    )

    runtime_dict = _build_runtime_dict(
        axes=resolved_axes, machine=machine, model_spec=model_spec,
        policy_out=policy_out, runtime_meta=runtime_meta,
        resolved_max_seqs=resolved_max_seqs, resolved_max_batched=resolved_max_batched,
        resolved_max_model_len=resolved_max_model_len, resolved_block_size=resolved_block_size,
        mtp_tokens=mtp_tokens, mtp_acceptance_length=resolved_mtp_accept,
        **runtime_options,
    )
    caller_explicit = frozenset(
        name for name, explicit in (
            ("graph_capture_mode", graph_capture_mode is not None),
            ("sp", bool(policy_out["explicit_sp"])),
            ("enable_torch_compile", policy_options["enable_torch_compile"] is not None),
            ("enable_npugraph_ex", runtime_options["enable_npugraph_ex"] is not None),
            ("multistream_overlap_shared_expert", policy_options["multistream_overlap_shared_expert"] is not None),
            ("moe_comm_mode", moe_comm_mode is not None),
            ("enable_fused_mc2", policy_options["enable_fused_mc2"] is not None or (
                canonical_track in {"shipping", "proposed"} and (
                    policy_out["enable_fused_mc2"] == 0
                    or (policy_out["mso"] and policy_out["execution_policy"].get("mso_source") == "caller")
                )
            )),
            ("enable_flashcomm1", policy_options["enable_flashcomm1"] is not None),
            ("recover_ssm", recover_ssm_explicit),
        ) if explicit
    )
    _apply_stack_and_lowerings(
        runtime_dict,
        model_spec=model_spec, model_dict=model_dict, machine=machine,
        sku=sku, hardware_backend=hardware_backend, workload_domain=workload_domain,
        stack_id=stack_id, norm_role=norm_role,
        va_profile=va_profile, va_recommended=va_recommended, raw_eager=raw_eager,
        track_raw_eager=track_raw_eager, canonical_track=canonical_track,
        caller_explicit=caller_explicit, v41_structural=v41_structural,
        axes=resolved_axes, notes=notes, **stack_options,
    )

    case_dict: dict[str, Any] = {
        "model": model_dict,
        "machine": _to_jsonable(machine),
        "runtime": runtime_dict,
        "workload": {"requests": requests},
        "slo": slo_dict,
    }
    return case_dict


_COMPOSE_OPTION_GROUPS: dict[str, tuple[str, ...]] = {
    "derivation": (
        "hardware_derivation", "aic_count", "aiv_count", "memory_bytes", "hbm_peak_bytes_per_s",
        "hbm_efficiency", "mte2_ceiling_bytes_per_s", "mte2_efficiency",
    ),
    "auto": (
        "quant", "layers", "ranks_per_node", "topology_preset", "va_recommended",
        "raw_eager", "feature_track", "runtime_stack", "optimizations",
        "exclude_optimizations", "engram_cpu_offload", "multistream_overlap_shared_expert",
        "enable_shared_expert_dp", "sp", "graph_capture_mode", "mtp_proposal_tokens",
        "mtp_acceptance_length", "kv_cache_dtype", "indexer_kv_dtype",
        "diffusion_options",
    ),
    "auto_extra": (
        "enable_fused_mc2", "enable_prefill_mc2", "enable_flashcomm1",
        "enable_torch_compile", "recover_ssm", "block_size",
        "allow_synthetic_gqa_draft",
        "inter_node_bw_gbps", "intra_node_bw_gbps", "intra_package_bw_gbps",
        "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
        "inter_node_latency_us", "intra_node_latency_us", "intra_package_latency_us",
        "superpod_size", "superpod_bw_gbps", "inter_pod_bw_gbps",
        "intra_bw_4p_gbps", "intra_bw_8p_gbps",
    ),
    "machine_options": (
        "num_devices", "ranks_per_node", "topology_preset",
        "inter_node_bw_gbps", "intra_node_bw_gbps", "intra_package_bw_gbps",
        "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
        "inter_node_latency_us", "intra_node_latency_us", "intra_package_latency_us",
        "superpod_size", "superpod_bw_gbps", "inter_pod_bw_gbps",
        "intra_bw_4p_gbps", "intra_bw_8p_gbps",
    ),
    "model_options": (
        "quant", "kv_cache_dtype", "indexer_kv_dtype", "layers",
        "n_routed_experts", "num_experts_per_tok", "promote_dense_to_moe",
    ),
    "mtp_options": ("mtp_proposal_tokens", "mtp_acceptance_length", "spec_method"),
    "scenario_options": (
        "prompt_tokens", "output_tokens", "concurrency", "prefix_tokens",
        "arrival_gap_ms", "ttft_slo_ms", "tpot_slo_ms", "require_scenario",
        "max_model_len", "max_num_seqs", "max_num_batched_tokens", "prefix_cache_key",
    ),
    "policy_options": (
        "sp", "enable_torch_compile", "multistream_overlap_shared_expert",
        "engram_cpu_offload", "enable_shared_expert_dp", "enable_flashcomm1",
        "enable_fused_mc2", "enable_prefill_mc2",
    ),
    "runtime_options": (
        "q_proj_tp", "o_proj_tp", "linear_proj_tp", "dcp_linear_tp",
        "mlp_tp", "shared_expert_tp", "lm_head_tp", "redundant_experts_per_rank",
        "collective_startup_mode", "matrix_compute_policy", "recover_ssm",
        "prefix_cache_mode", "prefix_read_mode", "homogeneous_graph_reuse",
        "enable_chunked_prefill", "async_scheduling", "enable_npugraph_ex",
        "enable_dbo",
        "pp_layer_partition", "draft_max_model_len", "draft_enforce_eager",
    ),
    "cp_options": (
        "enable_pcp_o_proj_weight_sharding", "enable_sfa_dcp_sharded_indexer",
        "dcp_q_replicate",
    ),
    "stack_options": (
        "runtime_stack", "optimizations", "exclude_optimizations", "_stack_phase", "diffusion_options",
    ),
}


def _select_group(scope: Mapping[str, Any], group: str) -> dict[str, Any]:
    return {key: scope[key] for key in _COMPOSE_OPTION_GROUPS[group]}


def compose_case(
    model: str | Path | Mapping[str, Any],
    hardware: str | Mapping[str, Any] = "a3",
    tp: int | None = None,
    dp: int | None = None,
    ep: int | None = None,
    pp: int | None = None,
    pcp: int | None = None,
    dcp: int | None = None,
    sp: bool | None = None,
    num_devices: int | None = None,
    ranks_per_node: int | None = None,
    quant: str | Mapping[str, Any] | None = None,
    layers: int | None = None,
    n_routed_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    promote_dense_to_moe: bool = False,
    allow_synthetic_gqa_draft: bool | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    concurrency: int | None = None,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    arrival_gap_ms: float = DEFAULT_ARRIVAL_GAP_MS,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_model_len: int | None = None,
    block_size: int | None = None,
    enable_chunked_prefill: bool = True,
    async_scheduling: bool = False,
    graph_capture_mode: str | None = None,
    mtp_proposal_tokens: int | None = None,
    mtp_acceptance_length: float | None = None,
    spec_method: str | None = None,
    draft_max_model_len: int | None = None,
    draft_enforce_eager: bool | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    inter_node_bw_gbps: float | None = None,
    intra_node_bw_gbps: float | None = None,
    intra_package_bw_gbps: float | None = None,
    inter_node_bw_util: float | None = None,
    intra_node_bw_util: float | None = None,
    intra_package_bw_util: float | None = None,
    inter_node_latency_us: float | None = None,
    intra_node_latency_us: float | None = None,
    intra_package_latency_us: float | None = None,
    topology_preset: str | None = None,
    superpod_size: int | None = None,
    superpod_bw_gbps: float | None = None,
    inter_pod_bw_gbps: float | None = None,
    intra_bw_4p_gbps: float | None = None,
    intra_bw_8p_gbps: float | None = None,
    va_recommended: bool | None = None,
    raw_eager: bool = False,
    pp_layer_partition: Sequence[int] | None = None,
    enable_shared_expert_dp: bool | None = None,
    *,
    enable_torch_compile: bool | None = None,
    enable_npugraph_ex: bool | None = None,
    multistream_overlap_shared_expert: bool | None = None,
    engram_cpu_offload: bool | None = None,
    enable_dbo: bool = False,
    moe_comm_mode: str | None = None,
    q_proj_tp: int = DEFAULT_LOCAL_WIDTH,
    o_proj_tp: int = DEFAULT_LOCAL_WIDTH,
    linear_proj_tp: int = DEFAULT_LOCAL_WIDTH,
    dcp_linear_tp: int = DEFAULT_LOCAL_WIDTH,
    mlp_tp: int = DEFAULT_LOCAL_WIDTH,
    shared_expert_tp: int = DEFAULT_LOCAL_WIDTH,
    lm_head_tp: int = DEFAULT_LOCAL_WIDTH,
    enable_flashcomm1: bool | None = None,
    enable_fused_mc2: int | None = None,
    enable_prefill_mc2: bool | None = None,
    enable_pcp_o_proj_weight_sharding: bool = False,
    enable_sfa_dcp_sharded_indexer: bool | None = None,
    dcp_q_replicate: bool = False,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    redundant_experts_per_rank: int = DEFAULT_REDUNDANT_EXPERTS,
    collective_startup_mode: str | None = None,
    matrix_compute_policy: str = "auto",
    recover_ssm: bool | None = None,
    prefix_cache_mode: str = "private",
    prefix_read_mode: str = "auto",
    homogeneous_graph_reuse: str = "off",
    prefix_cache_key: str = "",
    hardware_derivation: Mapping[str, Any] | None = None,
    aic_count: int | None = None,
    aiv_count: int | None = None,
    memory_bytes: int | None = None,
    hbm_peak_bytes_per_s: float | None = None,
    hbm_efficiency: Any = None,
    mte2_ceiling_bytes_per_s: float | None = None,
    mte2_efficiency: Any = None,
    runtime_stack: str | Path | Mapping[str, Any] | None = None,
    diffusion_options: Mapping[str, Any] | None = None,
    feature_track: str = "shipping",
    optimizations: Sequence[str] = (),
    exclude_optimizations: Sequence[str] = (),
    parallel: str | Mapping[str, Any] | None = None,
    deployment: str | None = None,
    deployment_mode: str | None = None,
    role: str | None = None,
    require_scenario: bool = False,
    _stack_phase: str | None = None,
) -> dict[str, Any]:
    """Synthesize and validate a complete simulation Case dictionary."""
    return _compose_case_from_options(locals())


def _compose_case_from_options(args: Mapping[str, Any]) -> dict[str, Any]:
    model, hardware = args["model"], args["hardware"]
    deployment, deployment_mode, role = args["deployment"], args["deployment_mode"], args["role"]
    pcp, parallel, diffusion_options = args["pcp"], args["parallel"], args["diffusion_options"]
    num_devices = args["num_devices"]
    prompt_tokens, output_tokens = args["prompt_tokens"], args["output_tokens"]
    ttft_slo_ms, tpot_slo_ms = args["ttft_slo_ms"], args["tpot_slo_ms"]
    if (
        deployment is not None and deployment_mode is not None
        and str(deployment).strip().lower() != str(deployment_mode).strip().lower()
    ):
        raise ModelingError(f"conflicting_deployment_mode:{deployment_mode!r}!={deployment!r}")
    eff_deployment = deployment_mode if deployment_mode is not None else deployment
    norm_role = str(role).strip().lower() if role is not None else None
    if norm_role is not None and norm_role not in _VALID_DEPLOYMENT_ROLES:
        raise ModelingError(f"invalid_deployment_role:{role}")
    if diffusion_options and pcp is None and parallel is None:
        pcp = 1
        for axis in ("ulysses_degree", "ring_degree", "cfg_parallel"):
            degree = diffusion_options.get(axis, 1)
            if type(degree) is not int or degree < 1:
                raise ModelingError(f"dit_parallel_degree_invalid:{axis}={degree!r}")
            pcp *= degree
    axes, auto_mode = _resolve_parallel_axes(
        tp=args["tp"], dp=args["dp"], ep=args["ep"], pp=args["pp"], pcp=pcp, dcp=args["dcp"],
        parallel=parallel, deployment=eff_deployment, role=norm_role, num_devices=num_devices,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
    )
    if auto_mode:
        auto_opts = {
            **_select_group(args, "auto"),
            **_select_group(args, "auto_extra"),
            **_select_group(args, "derivation"),
        }
        return _compose_auto_deployment(
            model, hardware, axes, num_devices=num_devices, prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
            deployment=eff_deployment, role=norm_role, **auto_opts,
        )
    grouped = {
        key: _select_group(args, key)
        for key in (
            "machine_options", "model_options", "mtp_options", "scenario_options",
            "policy_options", "runtime_options", "cp_options", "stack_options",
        )
    }
    if eff_deployment is not None:
        mode = validate_deployment_mode(eff_deployment)
        if norm_role is not None and norm_role != mode:
            raise ModelingError(f"conflicting_deployment_role:{mode}!={norm_role}")
        norm_role = mode
    case_dict, adapter, checkpoint = _compose_explicit_case(
        model, hardware, axes, norm_role, graph_capture_mode=args["graph_capture_mode"],
        raw_eager=args["raw_eager"], feature_track=args["feature_track"], va_recommended=args["va_recommended"],
        block_size=args["block_size"], allow_synthetic_gqa_draft=args["allow_synthetic_gqa_draft"],
        moe_comm_mode=args["moe_comm_mode"], **grouped,
    )
    return _finalize_composed_case(case_dict, adapter, checkpoint, **_select_group(args, "derivation"))


__all__ = [
    "HARDWARE_ALIASES",
    "HARDWARE_TOPOLOGY_ALIASES",
    "capture_keys",
    "compose_case",
    "prepare_speculation",
    "register_auto_deployment_solver",
    "resolve_case_contracts",
    "resolve_hardware_sku",
    "va_recommended_config",
]
