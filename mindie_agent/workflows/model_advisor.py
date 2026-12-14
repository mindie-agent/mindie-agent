# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Inspect checkpoint metadata and publish the canonical serving plan and launch bundle.

Simulation runs on CPU in a bounded local or remote worker. CampaignKernel
persists checkpoint evidence, solver receipts, and verified launch artifacts.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import json
import logging
import math
import os
import re
import signal
import sys
import tempfile
from argparse import Namespace
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.check.checkpoint import RemoteCheckpointRunner, scan_checkpoint_headers
from mindie_agent.core.api import Deadline
from mindie_agent.core.io import atomic_write_text, sha256_file_with_size
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.result import rehydrate_worker_error, serialize_worker_error
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    CalibrationSkuMismatchError,
    CampaignCancelledError,
    CampaignError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignSummary,
    DomainResult,
    DomainVerdict,
    FailureClass,
    ModelBlueprint,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import (
    CalibrationBundleIntegrityError,
    admit_calibration_bundle,
    discover_calibration_bundle,
)
from mindie_agent.workflows.calibration_staging import (
    build_calibration_bundle_stage,
    extract_calibration_bundle_stage,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    _sealed_resume_metadata,
    bind_sim_reproduction,
    inspect_campaign,
    resolve_campaigns_root,
    validate_workflow_model_target,
)

_LOGGER = logging.getLogger(__name__)
_DEFAULT_SIM_WORKER_TIMEOUT_S: float = 120.0 if os.name == "nt" else 60.0
_SIM_WORKER_PUBLICATION_RESERVE_S = 5.0
_SIM_WORKER_PUBLICATION_RESERVE_FRACTION = 0.1
_SOLVER_RUNNER_UP_LIMIT = 3

__all__ = (
    "ADVISOR_REPORT_SCHEMA",
    "MODEL_BLUEPRINT_SCHEMA",
    "WORKFLOW_TYPE",
    "AdvisorUsageError",
    "SkuProfile",
    "build_model_advisor_campaign_spec",
    "inspect_model_blueprint",
    "rank_parallel_strategies",
    "render_launch_sheets",
    "resolve_model_spec",
    "resolve_sku_profile",
    "resume_model_advisor",
    "run_model_advisor",
)

WORKFLOW_TYPE: WorkflowType = WorkflowType.MODEL_ADVISOR
MODEL_BLUEPRINT_SCHEMA: str = "mindie-model-blueprint/1"
ADVISOR_REPORT_SCHEMA: str = "mindie-model-advisor-report/1"
_WORKFLOW_SPEC_SCHEMA: str = "mindie-model-advisor-spec/1"
_PROVENANCE_SIM_BASELINE: str = "sim-builtin-baseline"
_ENGINE_TIER_PHASE_B: str = "phase_b_sim_causal"
_ENGINE_TIER_PHASE_B_INFEASIBLE: str = "phase_b_sim_infeasible"
_ENGINE_TIER_PARTIAL: str = "sim_partial"
_SERVING_PLAN_SCHEMA = "mindie-sim.serving-plan/2"
_SOLVE_RECEIPT_FIELDS = (
    "domain_outcome", "serving_plan", "infeasible_receipt", "coverage_receipt", "error_code",
    "resolved_deployment_bindings", "bottleneck_roofline",
)
_VALID_DEPLOYMENT_MODES: frozenset[str] = frozenset(
    {"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"}
)
_LAUNCH_DEPLOYMENT_MODES = frozenset({"colocated", "pd_disaggregated"})
_VALID_SIM_SOLVE_MODES: frozenset[str] = frozenset({"simulation", "modeling"})
_DEFAULT_TPOT_SLO_MS: float = 50.0
_DEFAULT_TTFT_SLO_MS: float = 2000.0
_MAX_SIM_GRANTED_WORKERS: int = 32
_REMOTE_B64_ARG_CHUNK_BYTES: int = 65_536
_MAX_REMOTE_PAYLOAD_B64_BYTES: int = 1_500_000
_GIB: float = float(1024**3)
_DEFAULT_HBM_SAFETY_CEILING: float = 0.90
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")

_KV_DTYPE_ALIASES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "c8": "int8", "fp8": "fp8_e4m3",
}
_KV_DTYPES = frozenset({"bf16", "fp16", "fp32", "int8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})


class AdvisorUsageError(CampaignError):
    """Fail-closed usage/validation error for `model-advisor` (ExitCode.USAGE_ERROR = 2)."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "ADVISOR_USAGE_ERROR",
        remediation: str = "Verify SKU, --sku-memory-gb, and topology arguments.",
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )



def _calibration_failure(
    message: str, *, error_code: str = "CALIBRATION_BUNDLE_INVALID", remediation: str | None = None,
) -> AdvisorUsageError:
    if remediation is not None:
        return AdvisorUsageError(message, error_code=error_code, remediation=remediation)
    return AdvisorUsageError(message, error_code=error_code)


_build_calibration_bundle_stage = partial(build_calibration_bundle_stage, failure=_calibration_failure)
_extract_calibration_bundle_stage = partial(extract_calibration_bundle_stage, failure=_calibration_failure)


_EMPTY_PEAKS: Mapping[str, float] = MappingProxyType({})


def _empty_peaks() -> Mapping[str, float]:
    return _EMPTY_PEAKS


@dataclass(frozen=True, slots=True)
class SkuProfile:
    """Resolved hardware preset and per-die HBM capacity with explicit provenance."""

    sku: str
    architecture: str
    hbm_capacity_gib: float
    hbm_capacity_source: str
    hbm_bytes_per_s: float | None = None
    vector_ops_per_s: float | None = None
    l2_bytes_per_die: int | None = None
    dies_per_package: int = 1
    compute_peaks: Mapping[str, float] = field(default_factory=_empty_peaks)
    topology_preset: str | None = None
    calibrated: bool = False
    warnings: tuple[str, ...] = ()
    intra_node_bytes_per_s: float | None = None
    inter_node_bytes_per_s: float | None = None
    physical_ranks_per_node: int | None = None
    catalog_hbm_capacity_gib: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "architecture": self.architecture,
            "hbm_capacity_gib": self.hbm_capacity_gib,
            "catalog_hbm_capacity_gib": self.catalog_hbm_capacity_gib,
            "hbm_capacity_source": self.hbm_capacity_source,
            "hbm_bytes_per_s": self.hbm_bytes_per_s,
            "vector_ops_per_s": self.vector_ops_per_s,
            "l2_bytes_per_die": self.l2_bytes_per_die,
            "dies_per_package": self.dies_per_package,
            "compute_peaks": dict(self.compute_peaks),
            "topology_preset": self.topology_preset,
            "calibrated": self.calibrated,
            "warnings": list(self.warnings),
            "intra_node_bytes_per_s": self.intra_node_bytes_per_s,
            "inter_node_bytes_per_s": self.inter_node_bytes_per_s,
            "physical_ranks_per_node": self.physical_ranks_per_node,
        }


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AdvisorUsageError(
            f"{name} must be an integer >= 1, got {value!r}",
            error_code="INVALID_PARAMETER",
        )
    return value


def _validate_optional_memory_gb(sku_memory_gb: float | None) -> float | None:
    if sku_memory_gb is None:
        return None
    if isinstance(sku_memory_gb, bool) or not isinstance(sku_memory_gb, (int, float)):
        raise AdvisorUsageError(
            f"--sku-memory-gb must be a positive finite number, got {sku_memory_gb!r}",
            error_code="INVALID_SKU_MEMORY",
        )
    val = float(sku_memory_gb)
    if not math.isfinite(val) or val <= 0.0:
        raise AdvisorUsageError(
            f"--sku-memory-gb must be a positive finite number, got {sku_memory_gb!r}",
            error_code="INVALID_SKU_MEMORY",
        )
    return val


def _normalize_stack_name(stack: str | None) -> str:
    from mindie_agent.integrations.api import DEFAULT_SERVING_STACK
    from mindie_agent.integrations.sim_adapter import normalize_serving_stack_id

    if stack is None:
        return DEFAULT_SERVING_STACK
    cleaned = stack.strip().lower() if isinstance(stack, str) else ""
    if not cleaned:
        raise AdvisorUsageError("A serving stack is required.", error_code="INVALID_STACK")
    return normalize_serving_stack_id(cleaned)


@cache
def _advisor_hardware_targets() -> Mapping[str, tuple[str, str | None]]:
    bridge = _load_sim_bridge()
    targets = {}
    for row in bridge._execute_cli(Namespace(command="catalog", hardware=True))["hardware"]:
        sku = row["sku"]
        targets[sku.casefold()] = (sku, None)
        for declaration in row["aliases"]:
            alias, _, preset = declaration.partition(" (")
            targets[alias] = (sku, preset.removesuffix(")") or None)
    return MappingProxyType(targets)


def resolve_sku_profile(
    sku: str,
    *,
    sku_memory_gb: float | None = None,
) -> SkuProfile:
    """Read hardware inventory and topology metadata from Sim."""
    if not isinstance(sku, str) or not sku.strip():
        raise AdvisorUsageError("Target --sku must be a non-empty Ascend SKU or alias.", error_code="MISSING_SKU")
    from mindie_agent.integrations.profiler_adapter import (
        _sim_export_services,
        resolve_hardware_sku,
    )

    override_gib = _validate_optional_memory_gb(sku_memory_gb)
    raw_sku = sku.strip()
    token = "".join(raw_sku.casefold().split())
    targets = _advisor_hardware_targets()
    target = targets.get(token)
    if target is None:
        legacy_sku = resolve_hardware_sku(token)
        if legacy_sku is not None:
            target = targets.get(legacy_sku.casefold())
    if target is not None:
        canonical_sku, topology = target
        inventory = _load_sim_bridge().list_sim_hardware_skus()
        if topology is None:
            topology = next((row["default_topology_preset"] for row in inventory if row["sku"] == canonical_sku), None)
        hw = _sim_export_services().compose_case(
            "qwen3-32b", canonical_sku, topology_preset=topology,
            runtime_stack="raw-eager", va_recommended=False,
        )["machine"]
        device = hw["device"]
        channels = hw["transfer_channels"]
        return SkuProfile(
            sku=canonical_sku,
            architecture=hw["architecture"],
            hbm_capacity_gib=override_gib or device["memory_bytes"] / _GIB,
            catalog_hbm_capacity_gib=device["memory_bytes"] / _GIB,
            hbm_capacity_source="user_override(--sku-memory-gb)" if override_gib else "sim.device.memory_bytes",
            hbm_bytes_per_s=device["rates"]["hbm"],
            vector_ops_per_s=device["rates"]["vector"],
            l2_bytes_per_die=device["buffers"].get("l2"),
            dies_per_package=hw["dies_per_package"],
            compute_peaks=MappingProxyType(device["compute_peaks"]),
            topology_preset=topology,
            calibrated=True,
            intra_node_bytes_per_s=channels["d2d_intra_node"]["effective_uni_bw_gbps"] * 1e9,
            inter_node_bytes_per_s=channels["d2d_inter_node"]["effective_uni_bw_gbps"] * 1e9,
            physical_ranks_per_node=hw["physical_ranks_per_node"],
        )
    if override_gib is None:
        raise AdvisorUsageError(
            f"Unrecognized hardware SKU {raw_sku!r}.",
            error_code="UNRECOGNIZED_SKU_MEMORY_REQUIRED",
            remediation="Pass a canonical Ascend SKU.",
        )
    return SkuProfile(
        sku=raw_sku, architecture="custom", hbm_capacity_gib=override_gib,
        hbm_capacity_source="user_override(--sku-memory-gb)",
        warnings=("unrecognized_sku_no_sim_hardware_preset",),
    )


def _validate_solver_hardware(profile: SkuProfile, hbm_safety_ceiling: float) -> None:
    if not profile.calibrated:
        raise AdvisorUsageError(f"Unsupported simulation SKU {profile.sku!r}.", error_code="SIM_SKU_UNSUPPORTED")
    if (
        hbm_safety_ceiling != _DEFAULT_HBM_SAFETY_CEILING
        or (profile.catalog_hbm_capacity_gib is not None and profile.hbm_capacity_gib > profile.catalog_hbm_capacity_gib)
    ):
        raise AdvisorUsageError(
            "Advisor uses HBM capacity and reserves from the canonical solver hardware preset.",
            error_code="SIM_HBM_OVERRIDE_UNSUPPORTED",
            remediation="Select the SKU with the required canonical per-die HBM capacity.",
        )


def _derive_model_id(model: str | Path, config_json: Mapping[str, Any]) -> str:
    name_hint = config_json.get("_name_or_path")
    raw = str(name_hint).strip() if isinstance(name_hint, str) and name_hint.strip() else str(model)
    if ":" in raw and not raw.startswith(("/", ".", "~")):
        _, tail = raw.split(":", 1)
        raw = tail or raw
    p = Path(raw)
    leaf = p.parent.name if p.name == "config.json" and p.parent.name else p.name
    slug = _SLUG_RE.sub("-", leaf.strip()).strip("-").lower() or "unknown-model"
    return f"custom:{slug}"


def _recipe_from_headers(
    dtype_hist: Mapping[str, int],
    qmarkers: Mapping[str, bool],
) -> str:
    if qmarkers.get("has_qweight"):
        return "W4A16_GPTQ" if qmarkers.get("has_g_idx") else "W4A16_AWQ"
    if qmarkers.get("has_fp8_tensors") or qmarkers.get("has_weight_scale_inv"):
        return "FP8_BLOCKWISE"
    if qmarkers.get("has_i8_tensors") and (
        qmarkers.get("has_deq_scale") or qmarkers.get("has_weight_scale")
    ):
        return "W8A8"
    if qmarkers.get("has_i8_tensors"):
        return "INT8"
    if dtype_hist.get("BF16", 0) > 0:
        return "BF16"
    if dtype_hist.get("F16", 0) > 0:
        return "FP16"
    if dtype_hist.get("F32", 0) > 0:
        return "FP32"
    return "BF16"


def _compose_advisor_case(model: Any, **options: Any) -> dict[str, Any]:
    from mindie_agent.integrations.sim_adapter import project_advisor_model

    return project_advisor_model(model, **options)


def _project_architecture(model: Mapping[str, Any]) -> dict[str, Any]:
    plans = model["layer_plans"]
    facts = model["catalog_facts"]
    recurrent = [p for p in plans if p["attention"] in {"kda", "gdn", "ssm", "mamba", "linear_attention"}]
    linear_ids = [p["index"] for p in recurrent]
    mla = model["mla"]
    attn_kind = "mla" if mla else model["attention"]
    if attn_kind == "gqa" and model["num_kv_heads"] == model["num_heads"]:
        attn_kind = "mha"
    moe_plans = [p for p in plans if p["num_experts"]]
    dense_ids = [p["index"] for p in plans if not p["num_experts"]]
    moe = None
    if moe_plans:
        example = max(moe_plans, key=lambda p: p["num_experts"])
        moe = {
            "n_routed_experts": example["num_experts"],
            "num_experts_per_tok": example["top_k"],
            "moe_intermediate_size": example["moe_intermediate_size"],
            "n_shared_experts": example["num_shared_experts"],
            "shared_expert_intermediate_size": example["moe_intermediate_size"],
            "first_k_dense_replace": moe_plans[0]["index"],
            "dense_layer_ids": dense_ids,
            "moe_layer_ids": [p["index"] for p in moe_plans],
        }
    family = "hybrid_linear" if recurrent else "dense" if attn_kind == "mha" else attn_kind
    layer_groups: dict[tuple[str, str], list[int]] = {}
    for plan in plans:
        layer_groups.setdefault((plan["attention"], plan["ffn"]), []).append(plan["index"])
    return {
        "model_type": facts["model_type"],
        "architecture_family": f"{family}_moe" if moe else family,
        "hidden_size": model["hidden_size"],
        "vocab_size": model["vocab_size"],
        "tie_word_embeddings": model["tie_word_embeddings"],
        "num_hidden_layers": model["layers"],
        "intermediate_size": model["intermediate_size"],
        "max_position_embeddings": facts.get("max_position_embeddings") or 32768,
        "layer_groups": [
            {"layer_ids": ids, "attention_kind": attn, "ffn_kind": ffn}
            for (attn, ffn), ids in layer_groups.items()
        ],
        "full_attn_layer_ids": [p["index"] for p in plans if p["index"] not in linear_ids and p["attention"] != "none"],
        "linear_attn_layer_ids": linear_ids,
        "attention": {
            "attention_kind": attn_kind,
            "num_attention_heads": model["num_heads"],
            "num_key_value_heads": model["num_kv_heads"],
            "head_dim": model["head_dim"],
            "mla": mla,
            "linear_attention": {"state_bytes_per_request": model["state_bytes_per_request"]} if recurrent else None,
        },
        "moe": moe,
        "mtp_layers": facts.get("num_nextn_predict_layers", 0),
        "has_vision_tower": bool(model["vision"] or facts.get("vision_present")),
        "detected_features": sorted({p["attention"] for p in plans} | {p["ffn"] for p in plans}),
    }


def _project_quantization(scan: Mapping[str, Any], model: Mapping[str, Any], weights: Mapping[str, Any]) -> dict[str, Any]:
    quant = model["quant"]
    dtype_hist = scan.get("dtype_histogram") or {}
    description = scan.get("quant_model_description") or {}
    declared = (scan.get("config_json") or {}).get("text_config") or scan["config_json"]
    recipe = (description.get("model_quant_type") or quant["name"]).upper()
    source = "sim_catalog"
    if description.get("model_quant_type"):
        source = "modelslim_description"
    elif dtype_hist and not declared.get("quantization_config"):
        source = "safetensors_header_dtypes"
        recipe = _recipe_from_headers(dtype_hist, (scan.get("tensor_name_patterns") or {}).get("quant_markers") or {})
    elif recipe == "BF16" and model["weight_dtype"] == "fp16":
        recipe = "FP16"
    if recipe.startswith(("AWQ", "GPTQ")):
        recipe = f"W4A16_{recipe}"
    weight_format = quant["weight_format"]
    expert_weight_format = quant["expert_weight_format"]
    weight_bits = min(_weight_format_bits(weight_format), _weight_format_bits(expert_weight_format))
    return {
        "recipe": recipe,
        "source_evidence": source,
        "header_dtypes": sorted(dtype_hist),
        "weight_bits": weight_bits,
        "weight_format": weight_format,
        "expert_weight_format": expert_weight_format,
        "activation_format": quant["activation_format"],
        "kv_dtype": quant["kv_dtype"],
        "effective_bytes_per_param": round(weights["total_bytes"] / max(1, weights["total_params"]), 4),
        "scale_and_zp_bytes": weights["by_category"]["quant_scales"]["bytes"],
        "excluded_unquantized_categories": list(quant["exclusions"]),
        "kv_quant_supported_by_checkpoint": bool(description.get("kv_cache_type") or quant["kv_dtype"] in {"int8", "fp8_e4m3"}),
    }


def _weight_format_bits(fmt: str) -> int:
    return int(re.search(r"\d+", fmt)[0])


def _catalog_weight_accounting(case: Mapping[str, Any]) -> dict[str, Any]:
    model = case["model"]
    facts = model["catalog_facts"]
    total_params = int(facts["parameter_count_body"])
    resident_bytes, scale_bytes = _load_sim_bridge().advisor_checkpoint_weight_bytes(case)
    return {
        "total_params": total_params,
        "active_params_per_token": _load_sim_bridge().active_body_parameter_count(case, total_params),
        "total_bytes": resident_bytes,
        "by_category": {
            "quant_scales": {"bytes": scale_bytes, "shard_rule": "follows_parent_weight", "layer_scoped": True},
        },
    }


def resolve_model_spec(
    model: str | Path, *, host: str | None, remote_runner: RemoteCheckpointRunner | None,
    max_shards: int = 512,
) -> dict[str, Any]:
    """Resolve an explicit checkpoint or a registered model to blueprint scan inputs."""
    from difflib import get_close_matches

    from mindie_agent.integrations.sim_adapter import (
        list_sim_catalog_model_identities,
        load_catalog_config,
    )

    raw = str(model)
    path = Path(raw).expanduser()
    if host or isinstance(model, Path) or path.exists() or any(sep in raw for sep in ("/", "\\", ":")) or raw.endswith(".json"):
        return scan_checkpoint_headers(model if host or ":" in raw else path, host=host, remote_runner=remote_runner, max_shards=max_shards)
    catalog = load_catalog_config(raw)
    if catalog is None:
        names = [row["key"] for row in list_sim_catalog_model_identities()]
        matches = get_close_matches(raw, names, n=3) or ["qwen3-32b", "deepseek-v3", "kimi-k3"]
        raise AdvisorUsageError(
            f"Unknown model {raw!r}. Try {', '.join(matches)}.",
            error_code="MODEL_NOT_FOUND",
            remediation="Run `mindie sim catalog` or supply a checkpoint directory or config.json.",
        )
    scan = scan_checkpoint_headers(catalog.path, max_shards=max_shards)
    scan.update(model_path=catalog.key, source_kind="catalog_config")
    return scan


def inspect_model_blueprint(
    model: str | Path,
    *,
    host: str | None = None,
    remote_runner: RemoteCheckpointRunner | None = None,
    max_shards: int = 512,
) -> ModelBlueprint:
    """[Cohesive-Pipeline] Inspect a local or remote checkpoint via SSOT header scan into a canonical ModelBlueprint."""
    scan = resolve_model_spec(
        model,
        host=host,
        remote_runner=remote_runner,
        max_shards=max_shards,
    )
    raw_config = scan["config_json"]
    cfg = {**raw_config, **(raw_config.get("text_config") or {})}
    inspection_mode = str(scan.get("inspection_mode") or "config_only")
    source_model: Any = scan["model_path"] if scan["source_kind"] == "catalog_config" else (
        raw_config if scan.get("host") else Path(scan["model_path"])
    )
    if cfg.get("model_type") == "qwen3_next" and "head_dim" not in cfg:
        # Older Qwen3-Next configs imply the head width and use the routed-expert alias.
        cfg["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
        cfg.setdefault("num_experts", cfg.get("n_routed_experts", 0))
        raw_config = {**raw_config, "text_config": cfg} if "text_config" in raw_config else cfg
        source_model = raw_config
    declared_quant = cfg.get("quantization_config") or scan.get("quant_model_description")
    checkpoint_quant = "auto" if declared_quant and scan["source_kind"] != "catalog_config" else None
    try:
        case = _compose_advisor_case(source_model, quant=checkpoint_quant)
    except ValueError as exc:
        raise AdvisorUsageError(str(exc), error_code="INVALID_MODEL_GEOMETRY") from exc
    canonical = case["model"]
    architecture = _project_architecture(canonical)
    moe_block = architecture["moe"]

    if inspection_mode == "safetensors_headers" and int(scan.get("total_weight_bytes") or 0) > 0:
        cat_acc = scan.get("category_accounting") or {}
        scale_parents = scan.get("scale_parent_bytes") or {}
        total_params = int(scan.get("total_params") or 0)
        routed_params = int((cat_acc.get("moe_routed_experts") or {}).get("params") or 0)
        if moe_block is not None and routed_params > 0:
            active_routed = int(
                routed_params
                * (moe_block["num_experts_per_tok"] / max(1, moe_block["n_routed_experts"]))
            )
            active_params = max(1, total_params - routed_params + active_routed)
        else:
            active_params = max(1, total_params)
        by_category = {
            "embedding": {
                "bytes": int((cat_acc.get("embedding") or {}).get("bytes") or 0),
                "shard_rule": "col_parallel",
                "layer_scoped": False,
            },
            "lm_head": {
                "bytes": int((cat_acc.get("lm_head") or {}).get("bytes") or 0),
                "shard_rule": "col_parallel",
                "layer_scoped": False,
            },
            "attn_projections": {
                "bytes": int((cat_acc.get("attn_projections") or {}).get("bytes") or 0),
                "shard_rule": "tp_sharded",
                "layer_scoped": True,
            },
            "linear_attn": {
                "bytes": int((cat_acc.get("linear_attn") or {}).get("bytes") or 0),
                "shard_rule": "tp_sharded",
                "layer_scoped": True,
            },
            "ffn_dense": {
                "bytes": int((cat_acc.get("ffn_dense") or {}).get("bytes") or 0),
                "shard_rule": "tp_sharded",
                "layer_scoped": True,
            },
            "moe_routed_experts": {
                "bytes": int((cat_acc.get("moe_routed_experts") or {}).get("bytes") or 0),
                "shard_rule": "expert_parallel",
                "layer_scoped": True,
            },
            "moe_shared_experts": {
                "bytes": int((cat_acc.get("moe_shared_experts") or {}).get("bytes") or 0),
                "shard_rule": "tp_sharded",
                "layer_scoped": True,
            },
            "moe_gate_and_norms": {
                "bytes": int((cat_acc.get("moe_gate_and_norms") or {}).get("bytes") or 0),
                "shard_rule": "replicated",
                "layer_scoped": True,
            },
            "quant_scales": {
                "bytes": int((cat_acc.get("quant_scales") or {}).get("bytes") or 0),
                "shard_rule": "follows_parent_weight",
                "layer_scoped": True,
                "by_parent": dict(scale_parents),
            },
            "mtp": {
                "bytes": int((cat_acc.get("mtp") or {}).get("bytes") or 0),
                "shard_rule": "mixed",
                "layer_scoped": False,
            },
            "vision": {
                "bytes": int((cat_acc.get("vision") or {}).get("bytes") or 0),
                "shard_rule": "mixed",
                "layer_scoped": False,
            },
            "unclassified": {
                "bytes": int((cat_acc.get("unclassified") or {}).get("bytes") or 0),
                "shard_rule": "replicated_conservative",
                "tensor_names": list(scan.get("unclassified_sample_names") or []),
            },
        }
        weight_accounting = {
            "total_params": total_params,
            "active_params_per_token": active_params,
            "total_bytes": int(scan.get("total_weight_bytes") or 0),
            "by_category": by_category,
        }
        provenance = "safetensors-headers"
    else:
        weight_accounting = _catalog_weight_accounting(case)
        provenance = "config-only-theoretical"

    quantization = _project_quantization(scan, canonical, weight_accounting)

    clean_scan_model_path = str(scan.get("model_path") or model)
    source_block = {
        "kind": str(scan.get("source_kind") or "local_dir"),
        "location": (
            f"{scan['host']}:{clean_scan_model_path}"
            if scan.get("host")
            else clean_scan_model_path
        ),
        "host": scan.get("host"),
        "model_path": clean_scan_model_path,
        "inspection_mode": inspection_mode,
        "wire_transfer_bytes": int(scan.get("wire_transfer_bytes") or 0),
        "shard_count": int(scan.get("shard_count") or 0),
        "tensor_count": int(scan.get("tensor_count") or 0),
        "checkpoint_total_bytes": int(
            scan.get("checkpoint_file_bytes") or weight_accounting["total_bytes"]
        ),
        "scan_fingerprint_sha256": str(scan.get("scan_fingerprint_sha256") or ""),
    }

    sim_projection = {
        "hf_config": raw_config,
        "catalog_model": canonical,
        "modelslim_quant_summary": scan.get("quant_model_description") or None,
    }
    model_id = _derive_model_id(model, cfg)
    warnings_tuple = tuple(str(w) for w in (scan.get("warnings") or ()))

    bp_digest_body = {
        "schema_version": MODEL_BLUEPRINT_SCHEMA,
        "model_id": model_id,
        "source": source_block,
        "architecture": architecture,
        "quantization": quantization,
        "weight_accounting": weight_accounting,
    }
    blueprint_sha = hashlib.sha256(
        json.dumps(bp_digest_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()

    return ModelBlueprint(
        schema_version=MODEL_BLUEPRINT_SCHEMA,
        model_id=model_id,
        blueprint_sha256=blueprint_sha,
        source=source_block,
        architecture=architecture,
        quantization=quantization,
        weight_accounting=weight_accounting,
        sim_config_projection=sim_projection,
        warnings=warnings_tuple,
        provenance=provenance,
    )


def _blueprint_dict(blueprint: ModelBlueprint | Mapping[str, Any]) -> Mapping[str, Any]:
    return blueprint.to_dict() if isinstance(blueprint, ModelBlueprint) else blueprint


_REMOTE_HOST_PATH_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]+):(.+)$")


def _normalize_launch_model_path(
    raw_model: str,
    bp_dict: Mapping[str, Any] | None = None,
) -> tuple[str, str | None]:
    """Strip `<host>:` prefix and trailing `/config.json` for launch scripts, preserving host metadata."""
    source = bp_dict.get("source") if isinstance(bp_dict, Mapping) else None
    src_host = (
        str(source.get("host")).strip()
        if isinstance(source, Mapping) and source.get("host")
        else None
    )
    src_model_path = (
        str(source.get("model_path")).strip()
        if isinstance(source, Mapping) and source.get("model_path")
        else None
    )
    raw = str(raw_model or "").strip()
    parsed_host: str | None = src_host
    candidate_path = raw

    if src_model_path and (not raw or (src_host and raw.startswith(f"{src_host}:"))):
        candidate_path = src_model_path
    else:
        m = _REMOTE_HOST_PATH_RE.match(raw)
        if m is not None:
            prefix, rest = m.group(1), m.group(2)
            # Never confuse URI schemes (http://) or Windows drive letters (C:\) with SSH host aliases.
            if not rest.startswith("//") and len(prefix) > 1:
                parsed_host = parsed_host or prefix
                candidate_path = rest

    if src_model_path and not parsed_host:
        candidate_path = src_model_path
    if candidate_path.endswith("/config.json") or candidate_path.endswith("\\config.json"):
        trimmed = candidate_path[: -len("config.json")].rstrip("/\\")
        candidate_path = trimmed or "/"
    return candidate_path, parsed_host


def _target_weight_recipe(bp: Mapping[str, Any], dtype: str, quant: str) -> tuple[str, bool]:
    for value in (quant, dtype):
        if value and value.strip().lower() != "auto":
            return value.strip().upper(), True
    evidence = bp.get("quantization")
    source = evidence.get("recipe") if isinstance(evidence, Mapping) else None
    if not isinstance(source, str) or source.strip().lower() in {"", "auto", "unknown"}:
        raise AdvisorUsageError("Blueprint has no resolved weight recipe", error_code="INVALID_MODEL_EVIDENCE")
    return source.strip().upper(), False


def _validated_blueprint_architecture(bp: Mapping[str, Any]) -> Mapping[str, Any]:
    def require_geometry(record: Any, *keys: str) -> None:
        if not isinstance(record, Mapping) or any(
            type(record.get(key)) is not int or record[key] <= 0 for key in keys
        ):
            raise AdvisorUsageError(
                f"Blueprint requires positive integer geometry for {', '.join(keys)}",
                error_code="INVALID_MODEL_EVIDENCE",
            )

    arch = bp.get("architecture")
    require_geometry(arch, "num_hidden_layers", "hidden_size", "vocab_size", "intermediate_size")
    attention = arch.get("attention")
    require_geometry(attention, "num_attention_heads", "num_key_value_heads", "head_dim")
    mla = attention.get("mla")
    if mla is not None or attention.get("attention_kind") == "mla":
        require_geometry(mla, "kv_lora_rank", "qk_rope_head_dim")
        if "index_head_dim" in mla and (type(mla["index_head_dim"]) is not int or mla["index_head_dim"] < 0):
            raise AdvisorUsageError("Invalid MLA index dimension", error_code="INVALID_MODEL_EVIDENCE")
    moe = arch.get("moe")
    if moe is not None or str(arch.get("architecture_family", "")).endswith("_moe"):
        require_geometry(moe, "n_routed_experts", "num_experts_per_tok")
        if moe["num_experts_per_tok"] > moe["n_routed_experts"]:
            raise AdvisorUsageError("MoE routing exceeds the expert count", error_code="INVALID_MODEL_EVIDENCE")
    return arch


def _load_sim_bridge() -> Any:
    """Lazily import `mindie_agent.integrations.sim_adapter` inside function scope (ISO-03)."""
    return importlib.import_module("mindie_agent.integrations.sim_adapter")


def _is_sim_engine_available() -> tuple[bool, str | None]:
    from mindie_agent.integrations.sim_adapter import sim_engine_available

    return sim_engine_available()


def _normalize_deployment_mode(deployment_mode: str) -> str:
    norm = deployment_mode.strip().lower() if isinstance(deployment_mode, str) else ""
    if norm not in _VALID_DEPLOYMENT_MODES:
        raise AdvisorUsageError(
            f"Invalid deployment_mode={deployment_mode!r}; expected one of {sorted(_VALID_DEPLOYMENT_MODES)}.",
            error_code="INVALID_DEPLOYMENT_MODE",
            remediation="Pass explicit --deployment-mode colocated|pd_disaggregated|pd_prefill|pd_decode.",
        )
    return norm


def _validate_use_sim(use_sim: bool | None) -> bool | None:
    if use_sim is not None and not isinstance(use_sim, bool):
        raise AdvisorUsageError(
            f"use_sim must be True, False, or None, got {use_sim!r}",
            error_code="INVALID_PARAMETER",
        )
    return use_sim


def _normalize_sim_solve_mode(sim_solve_mode: str) -> str:
    norm = sim_solve_mode.strip().lower() if isinstance(sim_solve_mode, str) else ""
    if norm not in _VALID_SIM_SOLVE_MODES:
        raise AdvisorUsageError(
            f"Invalid sim_solve_mode={sim_solve_mode!r}; expected one of {sorted(_VALID_SIM_SOLVE_MODES)}.",
            error_code="INVALID_PARAMETER",
        )
    return norm


def _validate_optional_positive_float(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdvisorUsageError(
            f"{name} must be a positive finite number, got {value!r}",
            error_code="INVALID_PARAMETER",
        )
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise AdvisorUsageError(
            f"{name} must be a positive finite number, got {value!r}",
            error_code="INVALID_PARAMETER",
        )
    return parsed


def _validate_optional_positive_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    return _validate_positive_int(value, name)


def _resolve_sim_granted_workers(
    offload_decision: Any = None,
    *,
    granted_workers: int | None = None,
) -> int:
    """Resolve bounded effective simulator worker count from offload decision or explicit override."""
    if granted_workers is not None:
        if isinstance(granted_workers, bool) or not isinstance(granted_workers, int) or granted_workers < 1:
            raise AdvisorUsageError(
                f"granted_workers must be a positive integer, got {granted_workers!r}.",
                error_code="INVALID_ARGUMENTS",
            )
        requested = granted_workers
    elif offload_decision is not None:
        raw_jobs = getattr(offload_decision, "resolved_jobs", 1)
        requested = (
            int(raw_jobs)
            if isinstance(raw_jobs, int) and not isinstance(raw_jobs, bool) and raw_jobs >= 1
            else 1
        )
    else:
        requested = 1
    return max(1, min(_MAX_SIM_GRANTED_WORKERS, requested))


def _build_placement_metadata(target: str, force_local: bool) -> dict[str, Any]:
    """Build canonical placement metadata persisted in campaign specs for faithful resume."""
    target = resolve_task_target(target, force_local=force_local) or target
    clean_target = str(target or "auto").strip() or "auto"
    eff_force = bool(force_local)
    if clean_target not in ("auto", "local"):
        mode = "remote"
        target_host: str | None = clean_target
    elif clean_target == "local" or eff_force:
        mode = "local"
        target_host = None
    else:
        mode = "auto"
        target_host = None
    return {
        "mode": mode,
        "target": clean_target,
        "target_host": target_host,
        "force_local": eff_force,
    }


def _restore_persisted_placement(meta: Mapping[str, Any]) -> tuple[str, bool]:
    """Restore `(target, force_local)` placement intent from persisted campaign metadata."""
    placement = meta.get("placement")
    if isinstance(placement, Mapping):
        mode = str(placement.get("mode") or "").strip().lower()
        raw_target = placement.get("target")
        raw_host = placement.get("target_host")
        raw_force = placement.get("force_local")
        if mode == "remote" and isinstance(raw_host, str) and raw_host.strip():
            return raw_host.strip(), (bool(raw_force) if raw_force is not None else False)
        if mode == "local":
            target_val = (
                raw_target.strip()
                if isinstance(raw_target, str) and raw_target.strip()
                else "local"
            )
            force_val = bool(raw_force) if raw_force is not None else (target_val != "local")
            return target_val, force_val
        if isinstance(raw_target, str) and raw_target.strip():
            return raw_target.strip(), (bool(raw_force) if raw_force is not None else False)
        return "auto", (bool(raw_force) if raw_force is not None else False)
    raw_top_target = meta.get("target")
    target_val = (
        raw_top_target.strip()
        if isinstance(raw_top_target, str) and raw_top_target.strip()
        else "auto"
    )
    return target_val, bool(meta.get("force_local", False))


def _resolve_resume_placement(
    meta: Mapping[str, Any],
    *,
    target: str | None,
    force_local: bool | None,
) -> tuple[str, bool]:
    """Restore persisted placement unless explicit resume override flags were supplied."""
    target = resolve_task_target(target, force_local=bool(force_local))
    persisted_target, persisted_force = _restore_persisted_placement(meta)
    if target is None and force_local is None:
        return persisted_target, persisted_force
    if target is not None and force_local is not None:
        return str(target), bool(force_local)
    if target is not None:
        return str(target), False
    if force_local:
        return "auto", True
    return persisted_target, False


def _empty_calibration_overlay(target_sku: str) -> dict[str, Any]:
    return {
        "applied": False,
        "bundle_path": None,
        "bundle_sha256": None,
        "stack_fingerprint": None,
        "bundle_sku": None,
        "target_sku": target_sku,
        "cross_sku_overlay": False,
        "covered_families": [],
        "baseline_fallback_families": [],
        "warnings": [],
    }


def _resolve_effective_calibration_bundle(
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    *,
    sku: str,
    auto_calibration: bool = True,
    cann_version: str | None = None,
    framework: str | None = None,
    calibration_data_home: Path | str | None = None,
) -> tuple[Path | str | Mapping[str, Any] | None, bool]:
    """Return `(effective_bundle, auto_discovered)` honoring `--no-auto-calibration`."""
    if calibration_bundle is not None:
        return calibration_bundle, False
    if not auto_calibration:
        return None, False
    discovered = discover_calibration_bundle(
        sku,
        cann_version=cann_version,
        framework=framework,
        data_home=calibration_data_home,
    )
    if discovered is not None:
        _LOGGER.info("Auto-discovered calibration bundle for SKU %s: %s", sku, discovered)
        return discovered, True
    return None, False


def _validate_and_load_calibration_bundle(
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    *,
    sku_profile: SkuProfile,
    allow_cross_sku_overlay: bool,
    auto_discovered: bool = False,
) -> dict[str, Any]:
    if calibration_bundle is None:
        return _empty_calibration_overlay(sku_profile.sku)
    try:
        overlay = admit_calibration_bundle(
            calibration_bundle, target_sku=sku_profile.sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
    except CalibrationBundleIntegrityError as exc:
        raise AdvisorUsageError(str(exc), error_code=exc.error_code) from exc
    overlay["auto_discovered"] = auto_discovered
    if auto_discovered:
        overlay["warnings"].insert(0, f"auto_calibration_bundle_loaded:{overlay['bundle_path']}")
    return overlay


@cache
def _sim_quant_catalog() -> Mapping[str, Any]:
    from mindie_agent.integrations.sim_adapter import _execute_cli

    return _execute_cli(Namespace(command="catalog", quant=True))["quant"]


def _map_quant_for_sim(bp_dict: Mapping[str, Any], dtype: str, quant: str) -> str | None:
    recipe, overridden = _target_weight_recipe(bp_dict, dtype, quant)
    if not overridden and (bp_dict.get("sim_config_projection") or {}).get("catalog_model"):
        # Sim can load the complete native per-category recipe from the checkpoint projection.
        return None
    key = recipe.lower()
    catalog = _sim_quant_catalog()
    canonical = catalog["aliases"].get(key, key)
    if canonical not in catalog["presets"] or canonical.endswith("c8"):
        raise AdvisorUsageError(f"Unsupported Sim weight recipe {recipe!r}", error_code="INVALID_QUANT_RECIPE")
    return canonical


def _map_kv_dtype_for_sim(kv_dtype: str) -> str | None:
    raw = kv_dtype.strip().lower()
    if raw in {"", "auto"}:
        return None
    canonical = _KV_DTYPE_ALIASES.get(raw, raw)
    if canonical not in _KV_DTYPES:
        raise AdvisorUsageError(f"Unsupported --kv-dtype {kv_dtype!r}.", error_code="INVALID_KV_DTYPE")
    return canonical


def _resolve_sim_scenario_tokens(
    max_model_len: int,
    prompt_tokens: int | None,
    output_tokens: int | None,
) -> tuple[int, int]:
    eff_output = (
        max(1, int(output_tokens))
        if output_tokens is not None
        else max(1, min(256, (max_model_len // 8) or 1))
    )
    if prompt_tokens is not None:
        eff_prompt = max(1, int(prompt_tokens))
    else:
        avail = max(1, max_model_len - eff_output)
        eff_prompt = max(1, min(avail, max(512, int(max_model_len * 0.75))))
    if eff_prompt + eff_output > max_model_len:
        raise AdvisorUsageError(
            "prompt_tokens + output_tokens exceeds max_model_len.", error_code="INVALID_CONTEXT_LENGTH",
        )
    return eff_prompt, eff_output


def _safe_round_float(val: Any, digits: int = 4) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return round(parsed, digits) if math.isfinite(parsed) else None


def _extract_parallel_tuple(cfg: Mapping[str, Any] | None) -> tuple[int, int, int, int] | None:
    if not isinstance(cfg, Mapping):
        return None
    par = cfg.get("parallel") or cfg.get("decode_parallel") or cfg.get("prefill_parallel")
    if not isinstance(par, Mapping):
        if any(k in cfg for k in ("tp", "dp", "ep", "pp")):
            par = cfg
        else:
            return None
    return (
        max(1, int(par.get("tp") or 1)),
        max(1, int(par.get("pp") or 1)),
        max(1, int(par.get("ep") or 1)),
        max(1, int(par.get("dp") or 1)),
    )


def _candidate_goodput(cfg: Mapping[str, Any]) -> float:
    value = cfg.get("sustainable_tps_per_die") or cfg.get("decode_tps_per_die")
    return float(value) if value is not None else -math.inf


def _extract_sim_causal_metrics(cfg: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(cfg, Mapping):
        return None
    par_dict = cfg.get("parallel") if isinstance(cfg.get("parallel"), Mapping) else None
    pre_par = cfg.get("prefill_parallel") if isinstance(cfg.get("prefill_parallel"), Mapping) else None
    dec_par = cfg.get("decode_parallel") if isinstance(cfg.get("decode_parallel"), Mapping) else None
    out: dict[str, Any] = {
        "deployment_mode": cfg.get("deployment_mode"),
        "feasible": bool(cfg.get("feasible", False)),
        "ttft_ms": _safe_round_float(cfg.get("ttft_ms"), 4),
        "tpot_ms": _safe_round_float(cfg.get("effective_tpot_ms") or cfg.get("tpot_ms"), 4),
        "decode_step_ms": _safe_round_float(cfg.get("decode_step_ms"), 4),
        "goodput_tps_per_die": _safe_round_float(
            cfg.get("sustainable_tps_per_die") or cfg.get("decode_tps_per_die"), 3
        ),
        "e2e_tps_per_die": _safe_round_float(cfg.get("e2e_tps_per_die"), 3),
        "b_feasible": int(cfg["b_feasible"]) if isinstance(cfg.get("b_feasible"), int) else None,
        "free_hbm_headroom_gib": _safe_round_float(cfg.get("free_hbm_headroom_gib"), 3),
        "operating_regime": cfg.get("operating_regime"),
        "limiting_constraint": cfg.get("limiting_constraint"),
        "infeasible_reason": cfg.get("infeasible_reason"),
    }
    if par_dict is not None:
        out["parallel"] = {
            axis: int(par_dict.get(axis) or 1) for axis in ("tp", "pp", "ep", "dp")
        }
    if pre_par is not None:
        out["prefill_parallel"] = {
            axis: int(pre_par.get(axis) or 1) for axis in ("tp", "pp", "ep", "dp")
        }
    if dec_par is not None:
        out["decode_parallel"] = {
            axis: int(dec_par.get(axis) or 1) for axis in ("tp", "pp", "ep", "dp")
        }
    if cfg.get("p_to_d_ratio") is not None:
        out["p_to_d_ratio"] = cfg.get("p_to_d_ratio")
    return out


def _extract_sim_efficiency_4d(solve_out: Mapping[str, Any]) -> dict[str, Any] | None:
    projected = solve_out.get("efficiency_4d")
    if isinstance(projected, Mapping) and "breakdown_by_family" in projected:
        roofline = projected["roofline"]
        metrics = projected["efficiency_4d"]
        step_ms = roofline["realized_ms"]
        top_raw = projected["breakdown_by_family"]
    else:
        # The winner roofline is available even when the optional efficiency report is omitted.
        winner = solve_out.get("bottleneck_roofline")
        if not isinstance(winner, Mapping) or not winner:
            return None
        winner_roofline = winner.get("roofline")
        roofline = winner_roofline if isinstance(winner_roofline, Mapping) else {}
        step_ms = winner.get("step_ms")
        winner_families = winner.get("top_families")
        top_raw = winner_families if isinstance(winner_families, list) else []
        metrics = {
            "compute_eff": roofline.get("cube_mfu"),
            "vector_eff": roofline.get("vec_mfu"),
            "memory_bw_eff": roofline.get("mbu"),
            "link_util": roofline.get("link_util"),
            "cv_overlap": roofline.get("cv_overlap"),
        }
    top_families = [
        {
            "family": str(row.get("family") or ""),
            "recipe": str(row.get("recipe") or ""),
            "duration_ms": _safe_round_float(row.get("duration_ms"), 4),
            "share_of_step": _safe_round_float(row.get("share_of_step"), 4),
        }
        for row in top_raw[:5]
        if isinstance(row, Mapping)
    ]
    return {
        "step_ms": _safe_round_float(step_ms, 4),
        **{key: _safe_round_float(metrics[key], 4) for key in (
            "compute_eff", "vector_eff", "memory_bw_eff", "link_util", "cv_overlap",
        )},
        "roofline_efficiency": _safe_round_float(roofline.get("roofline_efficiency"), 4),
        "top_families": top_families,
    }


def _solver_model(bp: Mapping[str, Any], *, remote_worker: bool) -> str | Mapping[str, Any]:
    source = bp.get("source") or {}
    model_path = source.get("model_path")
    if isinstance(model_path, str) and (
        source.get("kind") == "catalog_config" or (not remote_worker and not source.get("host"))
    ):
        return model_path
    return bp


def _validate_sim_result(result: Mapping[str, Any]) -> Mapping[str, Any]:
    if result.get("dev_zero_ctx_verified") is not True or result.get("stack_representable_only") is not True:
        raise AdvisorUsageError("Simulation result lacks required CPU or stack attestations.",
                                error_code="SIM_ATTESTATION_MISSING")
    solve = result.get("solve")
    if isinstance(solve, Mapping):
        domain = solve.get("domain_outcome")
        if domain == "ok" and solve.get("feasible") is True:
            plan = solve.get("serving_plan")
            best = (solve.get("recommended_deployment") or {}).get("best_configuration")
            if isinstance(plan, Mapping) and plan.get("schema") == _SERVING_PLAN_SCHEMA and isinstance(best, Mapping):
                return solve
        if isinstance(solve.get("error_code"), str):
            if (domain == "infeasible" and solve.get("feasible") is False
                    and isinstance(solve.get("infeasible_receipt"), Mapping)):
                return solve
            if domain == "partial" and isinstance(solve.get("coverage_receipt"), Mapping):
                return solve
    raise AdvisorUsageError("Simulation result lacks a canonical serving or failure receipt.",
                            error_code="SIM_RANKING_INVALID")


def _compact_sim_causal_ranking(
    sim_out: Mapping[str, Any],
    *,
    deployment_mode: str,
    solve_mode: str,
    provenance: str,
) -> dict[str, Any]:
    solve_out = sim_out["solve"]
    rec_dep = solve_out.get("recommended_deployment") or {}
    best_cfg = rec_dep.get("best_configuration")
    effective_best = _extract_sim_causal_metrics(best_cfg)
    causal_feasible = solve_out["feasible"]
    diagnostic = solve_out.get("infeasible_receipt") or {}
    runner_rows = (row for row in rec_dep.get("runner_ups") or () if isinstance(row, Mapping))
    runner_ups = [
        m
        for row in sorted(runner_rows, key=_candidate_goodput, reverse=True)[:_SOLVER_RUNNER_UP_LIMIT]
        if (m := _extract_sim_causal_metrics(row)) is not None
    ]
    ledger_raw = (
        solve_out.get("capacity_ledger")
        if isinstance(solve_out.get("capacity_ledger"), Mapping)
        else None
    )
    ledger_compact: dict[str, Any] | None = None
    if ledger_raw is not None:
        ledger_compact = {
            k: ledger_raw[k]
            for k in (
                "role",
                "hbm_capacity_gib",
                "weights_gib",
                "workspace_gib",
                "kv_per_seq_gib",
                "free_hbm_headroom_gib",
                "max_seqs_per_dp_vram",
                "feasible",
            )
            if k in ledger_raw
        }
    return {
        "schema": str(sim_out.get("schema") or "mindie-bridge.advisor-strategies/1"),
        "deployment_mode": str(sim_out.get("deployment_mode") or deployment_mode),
        "solve_mode": str(solve_out.get("mode") or solve_mode),
        "feasible": causal_feasible,
        "infeasible_reason": diagnostic.get("reason") or solve_out.get("error_code"),
        "winner_mode": rec_dep.get("winner_mode") if causal_feasible else None,
        "provenance": provenance,
        "dev_zero_ctx_verified": sim_out.get("dev_zero_ctx_verified") is True,
        "stack_representable_only": sim_out.get("stack_representable_only") is True,
        "predicted": effective_best,
        "best_configuration": effective_best,
        "efficiency_4d": _extract_sim_efficiency_4d(solve_out),
        "capacity_ledger": ledger_compact,
        "runner_ups": runner_ups if causal_feasible else [],
    }


def _dedupe_strings(*groups: Any) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for grp in groups:
        if not grp:
            continue
        for item in grp:
            txt = str(item).strip()
            if txt and txt not in seen:
                seen.add(txt)
                out.append(txt)
    return out


class _SimWorkerError(MindieCoreError):
    """Raised when an isolated or offloaded causal simulation worker crashes or times out."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        remediation: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        is_retryable = (error_code == "SIM_WORKER_TIMEOUT") if retryable is None else retryable
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                remediation
                if remediation is not None
                else (
                    "Offload to a remote Linux/Ascend server via `--target <alias>` "
                    "or increase `MINDIE_WORKFLOW_SIM_TIMEOUT_S`."
                )
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
            retryable=is_retryable,
        )


def _resolve_sim_worker_timeout_s(explicit: float | None = None, *, world_size: int = 1) -> float:
    if explicit is not None and math.isfinite(float(explicit)) and float(explicit) > 0:
        return float(explicit)
    env_name = "MINDIE_WORKFLOW_SIM_TIMEOUT_S"
    raw_env = os.environ.get(env_name, "")
    if not raw_env.strip():
        # Larger fleets add both ranks per replay and additional parallel widths.
        width_steps = max(1, world_size.bit_length() - 1)
        return _DEFAULT_SIM_WORKER_TIMEOUT_S * world_size * width_steps
    try:
        timeout = float(raw_env)
    except ValueError as exc:
        raise ValueError(f"invalid_timeout_env:{env_name}={raw_env!r}") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"invalid_timeout_env:{env_name}={raw_env!r}")
    return timeout


def _describe_crash_exit(exit_code: int | None) -> str:
    if exit_code is None:
        return "unknown signal"
    sig_num: int | None = None
    if exit_code < 0:
        sig_num = -exit_code
    elif exit_code >= 128:
        sig_num = exit_code - 128
    if sig_num is not None:
        try:
            sig_name = signal.Signals(sig_num).name
            return f"{sig_name} (rc={exit_code})"
        except ValueError:
            return f"signal {sig_num} (rc={exit_code})"
    return f"rc={exit_code}"


def _build_child_pythonpath_env() -> tuple[tuple[str, str], ...]:
    pkg_parent = str(Path(__file__).resolve().parents[2])
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if pkg_parent not in parts:
        parts.insert(0, pkg_parent)
    return (
        ("MINDIE_SIM_ZERO_DEVICE_CTX", "1"),
        ("PYTHONPATH", os.pathsep.join(parts)),
    )


def _restore_sim_worker_error(err: Mapping[str, Any], target_sku: str) -> Exception:
    message = str(err.get("message") or "Causal simulation worker failed.")
    if err.get("error_type") == "CalibrationSkuMismatchError" or "CALIBRATION_SKU_MISMATCH" in message:
        return CalibrationSkuMismatchError(str(err.get("bundle_sku") or "unknown"), target_sku)
    if err.get("error_type") == "AdvisorUsageError":
        return AdvisorUsageError(message, error_code=str(err.get("error_code") or "SIM_RANKING_FAILED"))
    return rehydrate_worker_error(err, default_message=message, default_error_code="SIM_WORKER_ERROR")


def _invoke_sim_rank_isolated(
    req_payload: Mapping[str, Any],
    *,
    target_sku: str,
    timeout_s: float,
    cancel_token=None,
) -> dict[str, Any]:
    """Run causal simulation ranking inside a bounded isolated child process (SIGSEGV/timeout safe)."""
    with tempfile.TemporaryDirectory(prefix="mindie-adv-sim-") as tmp_dir:
        req_path = Path(tmp_dir) / "req.json"
        resp_path = Path(tmp_dir) / "resp.json"
        req_path.write_text(
            json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        outcome = run_owned(
            ProcessSpec(
                argv=(
                    sys.executable,
                    "-m",
                    "mindie_agent.workflows.model_advisor",
                    "--_sim-rank-worker",
                    str(req_path),
                    str(resp_path),
                ),
                deadline=Deadline.from_timeout(timeout_s),
                cancel_token=cancel_token,
                env_overrides=_build_child_pythonpath_env(),
                max_capture_bytes=4 * 1024 * 1024,
            )
        )
        if outcome.cancelled:
            raise CampaignCancelledError(None, "Advisor worker cancelled")
        if outcome.timed_out:
            raise _SimWorkerError(
                f"Causal simulation worker timed out after {timeout_s:.1f}s.",
                error_code="SIM_WORKER_TIMEOUT",
            )
        exit_code = outcome.exit_code
        if exit_code is None or exit_code < 0 or exit_code >= 128:
            raise _SimWorkerError(
                f"Causal simulation worker crashed unexpectedly with {_describe_crash_exit(exit_code)}.",
                error_code="SIM_WORKER_CRASHED",
            )
        if resp_path.is_file():
            doc = json.loads(resp_path.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                if doc.get("ok") is True and isinstance(doc.get("result"), dict):
                    return dict(doc["result"])
                if isinstance(doc.get("error"), Mapping):
                    raise _restore_sim_worker_error(doc["error"], target_sku)
        stderr_txt = outcome.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(stderr_txt or f"Causal simulation worker exited with rc={exit_code}")


def _invoke_sim_rank_remote(
    req_payload: Mapping[str, Any],
    *,
    target_sku: str,
    offload_decision: Any,
    offload_policy: Any,
    offload_remote_runner: Any = None,
    timeout_s: float,
) -> dict[str, Any]:
    """Dispatch causal simulation ranking to a remote CPU-only host via offload.executor."""
    from mindie_agent.offload.executor import execute_offloaded

    raw_bytes = json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    b64_payload = base64.b64encode(raw_bytes).decode("ascii")
    if len(b64_payload) > _MAX_REMOTE_PAYLOAD_B64_BYTES:
        raise AdvisorUsageError(
            f"Remote simulation request payload exceeds {_MAX_REMOTE_PAYLOAD_B64_BYTES} bytes ({len(b64_payload)} bytes).",
            error_code="CALIBRATION_BUNDLE_TOO_LARGE",
        )
    b64_chunks = [
        b64_payload[idx : idx + _REMOTE_B64_ARG_CHUNK_BYTES]
        for idx in range(0, len(b64_payload), _REMOTE_B64_ARG_CHUNK_BYTES)
    ] or [""]
    eff_policy = replace(offload_policy, outer_timeout_s=max(float(timeout_s) + 15.0, 30.0))
    receipt = execute_offloaded(
        eff_policy,
        offload_decision,
        [
            "python3",
            "-m",
            "mindie_agent.workflows.model_advisor",
            "--_sim-rank-worker-b64",
            *b64_chunks,
        ],
        remote_runner=offload_remote_runner,
    )
    if receipt.error_code == "TIMEOUT":
        raise _SimWorkerError(
            f"Remote causal simulation on {offload_decision.target_host!r} timed out after {timeout_s:.1f}s.",
            error_code="SIM_WORKER_TIMEOUT",
        )
    if receipt.exit_code < 0 or receipt.exit_code >= 128:
        raise _SimWorkerError(
            f"Remote causal simulation on {offload_decision.target_host!r} crashed with "
            f"{_describe_crash_exit(receipt.exit_code)}.",
            error_code="SIM_WORKER_CRASHED",
        )
    parsed = receipt.parsed_json
    if isinstance(parsed, Mapping):
        if parsed.get("ok") is True and isinstance(parsed.get("result"), dict):
            return dict(parsed["result"])
        if isinstance(parsed.get("error"), Mapping):
            raise _restore_sim_worker_error(parsed["error"], target_sku)
    if receipt.error_code in ("REMOTE_PYTHON_TOO_OLD", "MISSING_EXTERNAL_PACKAGE"):
        raise MindieCoreError(
            str(receipt.error_message or receipt.error_code),
            error_code=str(receipt.error_code),
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    raise RuntimeError(
        str(receipt.error_message or receipt.stderr_tail or f"Remote sim worker exited with rc={receipt.exit_code}")
    )


def _validate_role_slos(mode: str, ttft: float | None, tpot: float | None) -> None:
    if mode == "pd_decode" and ttft is not None:
        raise AdvisorUsageError(
            "--ttft-slo-ms is unavailable for deployment mode 'pd_decode'",
            error_code="pd_decode_ttft_unavailable",
            remediation="Omit --ttft-slo-ms or select a deployment mode with a prefill role.",
        )
    if mode == "pd_prefill" and tpot is not None:
        raise AdvisorUsageError(
            "--tpot-slo-ms is unavailable for deployment mode 'pd_prefill'",
            error_code="pd_prefill_rejects_decode_sla",
            remediation="Omit --tpot-slo-ms or select a deployment mode with a decode role.",
        )

def rank_parallel_strategies(
    blueprint: ModelBlueprint | Mapping[str, Any],
    sku_profile: SkuProfile,
    *,
    num_cards: int = 8,
    num_nodes: int = 1,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    dtype: str = "auto",
    quant: str = "auto",
    kv_dtype: str = "auto",
    stack: str | None = None,
    hbm_safety_ceiling: float = _DEFAULT_HBM_SAFETY_CEILING,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    deployment_mode: str = "colocated",
    use_sim: bool | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    sim_solve_mode: str = "simulation",
    model_path: str | None = None,
    auto_discovered_calibration: bool = False,
    offload_decision: Any = None,
    offload_policy: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float | None = None,
    cancel_token=None,
) -> dict[str, Any]:
    """Project one unpinned canonical solver result into the advisor report."""
    bp = _blueprint_dict(blueprint)
    _validated_blueprint_architecture(bp)
    _validate_solver_hardware(sku_profile, hbm_safety_ceiling)
    norm_stack = _normalize_stack_name(stack)
    norm_dep_mode = _normalize_deployment_mode(deployment_mode)
    eff_use_sim = _validate_use_sim(use_sim)
    norm_solve_mode = _normalize_sim_solve_mode(sim_solve_mode)
    if eff_use_sim is False:
        norm_solve_mode = "modeling"
    num_cards = _validate_positive_int(num_cards, "num_cards")
    num_nodes = _validate_positive_int(num_nodes, "num_nodes")
    max_model_len = _validate_positive_int(max_model_len, "max_model_len")
    max_num_seqs = _validate_positive_int(max_num_seqs, "max_num_seqs")
    eff_prompt_opt = _validate_optional_positive_int(prompt_tokens, "prompt_tokens")
    eff_output_opt = _validate_optional_positive_int(output_tokens, "output_tokens")
    eff_ttft_opt = _validate_optional_positive_float(ttft_slo_ms, "ttft_slo_ms")
    eff_tpot_opt = _validate_optional_positive_float(tpot_slo_ms, "tpot_slo_ms")
    _validate_role_slos(norm_dep_mode, eff_ttft_opt, eff_tpot_opt)
    world_size = num_cards * num_nodes
    eff_timeout_s = _resolve_sim_worker_timeout_s(sim_timeout_s, world_size=world_size)
    cal_overlay = _validate_and_load_calibration_bundle(
        calibration_bundle,
        sku_profile=sku_profile,
        allow_cross_sku_overlay=allow_cross_sku_overlay,
        auto_discovered=auto_discovered_calibration,
    )
    is_remote_offload = bool(
        offload_decision is not None
        and getattr(offload_decision, "location", "local") == "remote"
        and offload_policy is not None
    )
    sim_available, unavail_reason = (True, None) if is_remote_offload else _is_sim_engine_available()
    if not sim_available:
        reason = unavail_reason or "sim_engine_unavailable"
        raise MindieCoreError(
            f"Causal simulation engine (mindie_sim) is required but unavailable: {reason}",
            error_code="SIM_ENGINE_UNAVAILABLE",
            remediation="Verify installation with `mindie doctor`.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )

    _load_sim_bridge().assert_dev_zero_ctx()
    eff_prompt, eff_output = _resolve_sim_scenario_tokens(max_model_len, eff_prompt_opt, eff_output_opt)
    eff_tpot_slo = (
        None
        if norm_dep_mode == "pd_prefill"
        else (eff_tpot_opt if eff_tpot_opt is not None else _DEFAULT_TPOT_SLO_MS)
    )
    eff_ttft_slo = (
        None
        if norm_dep_mode == "pd_decode"
        else (
            eff_ttft_opt
            if eff_ttft_opt is not None
            else (_DEFAULT_TTFT_SLO_MS if norm_dep_mode in ("pd_prefill", "pd_disaggregated") else None)
        )
    )

    eff_granted_workers = _resolve_sim_granted_workers(offload_decision)
    sim_kwargs: dict[str, Any] = {
        "num_devices": world_size,
        "ranks_per_node": num_cards,
        "prompt_tokens": eff_prompt,
        "output_tokens": eff_output,
        "tpot_slo_ms": eff_tpot_slo,
        "ttft_slo_ms": eff_ttft_slo,
        "mode": norm_solve_mode,
        "granted_workers": eff_granted_workers,
        "budget_s": eff_timeout_s - min(
            _SIM_WORKER_PUBLICATION_RESERVE_S, eff_timeout_s * _SIM_WORKER_PUBLICATION_RESERVE_FRACTION,
        ),
        # Keep the solved geometry so the worker can project the winning step directly.
        "efficiency_options": {"phase": "prefill" if norm_dep_mode == "pd_prefill" else "decode"},
    }
    if sku_profile.topology_preset is not None:
        sim_kwargs["topology_preset"] = sku_profile.topology_preset
    sim_quant = _map_quant_for_sim(bp, dtype, quant)
    if sim_quant is None and (bp.get("quantization") or {}).get("source_evidence") == "modelslim_description":
        sim_quant = (bp["sim_config_projection"].get("catalog_model") or {}).get("quant")
    if sim_quant is not None:
        sim_kwargs["quant"] = sim_quant
    if (resolved_kv := _map_kv_dtype_for_sim(kv_dtype)) is not None:
        sim_kwargs["kv_cache_dtype"] = resolved_kv
    sim_kwargs["max_sequences_per_dp"] = max_num_seqs

    render_launch = norm_dep_mode in _LAUNCH_DEPLOYMENT_MODES
    checkpoint = bp["source"]
    recipe, overridden = _target_weight_recipe(bp, dtype, quant)
    source_recipe = bp["quantization"]["recipe"]
    checkpoint_verified = (
        checkpoint.get("shard_count", 0) > 0 and checkpoint.get("tensor_count", 0) > 0
        and (not overridden or recipe.casefold() == source_recipe.casefold())
    )
    runtime_binding = {
        "model_path": model_path if checkpoint_verified and model_path else "/weights/<CHECKPOINT>",
        "max_model_len": max_model_len,
    }
    memory_cap_bytes = (
        int(sku_profile.hbm_capacity_gib * _GIB)
        if sku_profile.hbm_capacity_source.startswith("user_override") else None
    )

    serialized_cal_bundle: Any = None
    staged_cal_bundle: dict[str, Any] | None = None
    if isinstance(calibration_bundle, Mapping):
        serialized_cal_bundle = dict(calibration_bundle)
    elif calibration_bundle is not None:
        # Stage validated manifest + all referenced overlay bundle members for remote workers
        # so mindie_sim receives a real bundle directory and loads resource/fabric/primitive overlays.
        if is_remote_offload:
            staged_cal_bundle = _build_calibration_bundle_stage(calibration_bundle)
            serialized_cal_bundle = None
        else:
            serialized_cal_bundle = str(calibration_bundle)

    request = {
        "model": _solver_model(bp, remote_worker=is_remote_offload),
        "sku": sku_profile.sku,
        "deployment_mode": norm_dep_mode,
        "stack": norm_stack,
        "calibration_bundle": serialized_cal_bundle,
        "calibration_bundle_stage": staged_cal_bundle,
        "allow_cross_sku_overlay": allow_cross_sku_overlay,
        "stack_representable_only": True,
        "render_launch": render_launch,
        "runtime_binding": runtime_binding,
        "sim_kwargs": sim_kwargs,
        "max_model_len": max_model_len,
        "memory_cap_bytes": memory_cap_bytes,
    }
    if is_remote_offload:
        sim_out = _invoke_sim_rank_remote(
            request, target_sku=sku_profile.sku, offload_decision=offload_decision,
            offload_policy=offload_policy, offload_remote_runner=offload_remote_runner, timeout_s=eff_timeout_s,
        )
    else:
        sim_out = _invoke_sim_rank_isolated(
            request, target_sku=sku_profile.sku, timeout_s=eff_timeout_s,
            **({"cancel_token": cancel_token} if cancel_token is not None else {}),
        )
    solve = _validate_sim_result(sim_out)

    sim_provenance = str(
        sim_out.get("provenance")
        or _PROVENANCE_SIM_BASELINE
    )
    raw_sim_cal = sim_out.get("calibration_overlay")
    if isinstance(raw_sim_cal, Mapping):
        bundle_sha256 = cal_overlay["bundle_sha256"]
        sim_bundle_sha256 = raw_sim_cal.get("bundle_sha256")
        if sim_bundle_sha256 is not None and sim_bundle_sha256 != bundle_sha256:
            raise AdvisorUsageError(
                "Causal simulation calibration receipt does not match the admitted bundle.",
                error_code="CALIBRATION_BUNDLE_INVALID",
            )
        merged_cal_overlay: dict[str, Any] = {
            "applied": sim_bundle_sha256 is not None and raw_sim_cal.get("applied") is True,
            "admitted": bool(cal_overlay.get("admitted", False)),
            "auto_discovered": bool(cal_overlay.get("auto_discovered", auto_discovered_calibration)),
            "bundle_path": raw_sim_cal.get("bundle_path") or cal_overlay.get("bundle_path"),
            "bundle_sha256": bundle_sha256,
            "stack_fingerprint": raw_sim_cal.get("stack_fingerprint") or cal_overlay.get("stack_fingerprint"),
            "bundle_sku": cal_overlay.get("bundle_sku"),
            "target_sku": sku_profile.sku,
            "cross_sku_overlay": bool(
                raw_sim_cal.get("cross_sku_overlay", cal_overlay.get("cross_sku_overlay", False))
            ),
            "covered_families": list(
                raw_sim_cal.get("covered_families") or cal_overlay.get("covered_families") or ()
            ),
            "baseline_fallback_families": list(
                raw_sim_cal.get("baseline_fallback_families")
                or cal_overlay.get("baseline_fallback_families")
                or ()
            ),
            "warnings": _dedupe_strings(cal_overlay.get("warnings"), raw_sim_cal.get("warnings")),
        }
    else:
        merged_cal_overlay = cal_overlay.copy()
        merged_cal_overlay["auto_discovered"] = bool(
            cal_overlay.get("auto_discovered", auto_discovered_calibration)
        )

    if not merged_cal_overlay["applied"]:
        sim_provenance = _PROVENANCE_SIM_BASELINE

    sim_causal = _compact_sim_causal_ranking(
        sim_out,
        deployment_mode=norm_dep_mode,
        solve_mode=norm_solve_mode,
        provenance=sim_provenance,
    )
    sim_warnings = _dedupe_strings(
        merged_cal_overlay.get("warnings"),
        (sim_out.get("solve") or {}).get("warnings") if isinstance(sim_out.get("solve"), Mapping) else (),
        (sim_out.get("launch_config") or {}).get("warnings")
        if isinstance(sim_out.get("launch_config"), Mapping)
        else (),
    )
    domain = solve["domain_outcome"]
    feasible = solve["feasible"]
    recommendation = solve.get("recommended_deployment") or {}
    candidates = []
    recommended = None
    if feasible:
        winner = recommendation["best_configuration"]
        ordered = sorted((winner, *recommendation.get("runner_ups", ())), key=_candidate_goodput, reverse=True)
        for rank, candidate in enumerate(ordered, 1):
            tp, pp, ep, dp = _extract_parallel_tuple(candidate)
            row = {
                **(_extract_sim_causal_metrics(candidate) or {}),
                "rank": rank, "strategy_id": f"tp{tp}_pp{pp}_ep{ep}_dp{dp}",
                "tp": tp, "pp": pp, "ep": ep, "dp": dp,
            }
            if candidate is winner:
                if domain == "ok":
                    row["hbm"] = solve["capacity_ledger"]
                    row["kpi_receipt"] = solve["serving_plan"]["kpi_receipt"]
                recommended = row
            candidates.append(row)
    tier = {
        "ok": _ENGINE_TIER_PHASE_B,
        "infeasible": _ENGINE_TIER_PHASE_B_INFEASIBLE,
        "partial": _ENGINE_TIER_PARTIAL,
    }[domain]
    search = recommendation.get("search_coverage") or {}
    coverage = solve.get("coverage_receipt") or {}
    evaluated = search.get("exact_evaluated")
    exact = [row["disposition"] for row in coverage.get("candidate_results", ())
             if row["disposition"] in {"exact_pass", "exact_fail"}]
    feasible_count = search.get("feasible_count", exact.count("exact_pass") if len(exact) == evaluated else len(candidates))
    infeasible_count = search.get("infeasible_count")
    # Candidate receipts cover the exact evaluations. A short runner-up list
    # also exposes the full feasible set for solvers without those receipts.
    if (infeasible_count is None and coverage.get("status") == "complete" and evaluated is not None
            and (len(exact) == evaluated or "feasible_count" in search
                 or len(candidates) <= _SOLVER_RUNNER_UP_LIMIT or len(candidates) == evaluated)):
        infeasible_count = evaluated - feasible_count
    projected_efficiency = solve.get("efficiency_4d")
    return {
        "schema": "mindie-model-advisor-ranked/1",
        "mode": norm_solve_mode,
        "modeled_target": {"scope": "model", "deployment_mode": norm_dep_mode, "solve_mode": norm_solve_mode},
        "accelerator_use": (
            projected_efficiency.get("accelerator_use") if isinstance(projected_efficiency, Mapping) else None
        ),
        "requested_quantization": {"weight": sim_quant, "kv_cache": resolved_kv},
        "checkpoint_verified": checkpoint_verified,
        **{key: solve[key] for key in _SOLVE_RECEIPT_FIELDS if key in solve},
        "engine_tier": tier,
        "provenance": sim_provenance,
        "deployment_mode": norm_dep_mode,
        "feasible": feasible,
        "infeasible_reason": sim_causal["infeasible_reason"],
        "dev_zero_ctx_verified": True,
        "confidence_note": f"Canonical CPU solver outcome: {domain} ({sim_provenance}, {norm_dep_mode}).",
        "world_size": world_size,
        "num_cards": num_cards,
        "num_nodes": num_nodes,
        "ranks_per_node": num_cards,
        "evaluated_count": evaluated,
        "feasible_count": feasible_count,
        "infeasible_count": infeasible_count,
        "recommended": recommended,
        "feasible_strategies": candidates,
        "calibration_overlay": merged_cal_overlay,
        "sim_causal_ranking": sim_causal,
        "sim_launch_config": sim_out.get("launch_config") if feasible else None,
        "effective_sim_workers": eff_granted_workers,
        "warnings": sim_warnings,
    }


def render_launch_sheets(launch_config: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Project the independently verified adapter output without editing any script."""
    if not isinstance(launch_config, Mapping) or launch_config.get("codec_verified") is not True:
        raise AdvisorUsageError("The serving plan lacks an independently verified launch bundle.",
                                error_code="SIM_LAUNCH_UNVERIFIED")
    artifacts = launch_config.get("artifacts")
    status = launch_config.get("launch_status")
    stack = launch_config.get("stack")
    if (
        status not in {"template", "verified"} or not isinstance(stack, str) or not stack
        or not isinstance(artifacts, Mapping) or not artifacts
        or any(
            not isinstance(name, str) or not re.fullmatch(r"launch_[a-z0-9_]+\.sh", name)
            or not isinstance(script, str) or not script
            for name, script in artifacts.items()
        )
    ):
        raise AdvisorUsageError("The verified launch bundle has invalid artifact metadata.",
                                error_code="SIM_LAUNCH_UNVERIFIED")
    filename, script = next(iter(artifacts.items()))
    return {stack: {
        "filename": filename, "script": script,
        "artifacts": dict(artifacts), "codec_verified": True, "launch_status": status,
    }}


def _bound_advisor_report_under_64k(report: dict[str, Any]) -> str:
    """Serialize `advisor_report.v1.json` strictly bounded under SUMMARY_MAX_BYTES (64 KiB)."""
    encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if len(encoded.encode("utf-8")) < SUMMARY_MAX_BYTES:
        return encoded
    trimmed = dict(report)
    feasible = list(trimmed.get("feasible_strategies") or [])
    while len(feasible) > 1:
        feasible.pop()
        trimmed["feasible_strategies"] = feasible
        trimmed["feasible_strategies_truncated"] = True
        compact = json.dumps(trimmed, separators=(",", ":"), sort_keys=True, ensure_ascii=False) + "\n"
        if len(compact.encode("utf-8")) < SUMMARY_MAX_BYTES:
            return compact
    sim_rank = trimmed.get("sim_causal_ranking")
    if isinstance(sim_rank, Mapping):
        trimmed["sim_causal_ranking"] = {
            k: ([] if k == "runner_ups" else v) for k, v in sim_rank.items()
        }
    return json.dumps(trimmed, separators=(",", ":"), sort_keys=True, ensure_ascii=False) + "\n"


def _find_upstream_artifact_path(
    campaign_dir: Path,
    *,
    unit_id: str,
    kind: str,
) -> Path:
    snap = inspect_campaign(campaign_dir, unit_id=unit_id, include_attempts=False)
    if snap is not None:
        for unit in snap.get("units") or ():
            for art in reversed(unit.get("artifacts") or ()):
                if art.get("kind") == kind and not art.get("quarantined"):
                    art_path = Path(str(art["path"]))
                    if art_path.is_file() and sha256_file_with_size(art_path)[0] == art["sha256"]:
                        return art_path
    raise FileNotFoundError(
        f"Missing upstream artifact kind={kind!r} from unit {unit_id!r} in {campaign_dir}"
    )


def _mirror_out_file(out_dir: Path | None, filename: str, text: str, *, mode: int = 0o644) -> None:
    if out_dir is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / filename, text, mode=mode)


def _compute_advisor_env_fingerprint(sku_profile: SkuProfile) -> str:
    body = {
        "sku": sku_profile.sku,
        "architecture": sku_profile.architecture,
        "hbm_capacity_gib": sku_profile.hbm_capacity_gib,
        "hbm_capacity_source": sku_profile.hbm_capacity_source,
        "calibrated": sku_profile.calibrated,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    safe_sku = _SLUG_RE.sub("_", sku_profile.sku.lower()).strip("_") or "custom"
    return f"env-{safe_sku}-cpu-{digest}"


def _serialize_calibration_bundle_meta(
    calibration_bundle: Path | str | Mapping[str, Any] | None,
) -> str | dict[str, Any] | None:
    if calibration_bundle is None:
        return None
    if isinstance(calibration_bundle, Mapping):
        return json.loads(json.dumps(dict(calibration_bundle), ensure_ascii=False))
    return str(calibration_bundle)


def build_model_advisor_campaign_spec(
    *,
    model: str | Path,
    host: str | None = None,
    sku: str = "Ascend910B4-1",
    sku_memory_gb: float | None = None,
    num_cards: int = 8,
    num_nodes: int = 1,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    dtype: str = "auto",
    quant: str = "auto",
    kv_dtype: str = "auto",
    stack: str | None = None,
    out_dir: Path | str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    deployment_mode: str = "colocated",
    use_sim: bool | None = None,
    auto_calibration: bool = True,
    cann_version: str | None = None,
    calibration_data_home: Path | str | None = None,
    target: str = "auto",
    force_local: bool = False,
    allow_unverified_model: bool = False,
    **kwargs: Any,
) -> CampaignSpec:
    """[Cohesive-Pipeline] Build the 3-stage resumable CampaignSpec for Workflow 4 (`model-advisor`)."""
    if not str(model).strip():
        raise AdvisorUsageError("Target --model path is required.", error_code="MISSING_MODEL")
    clean_host = host.strip() if isinstance(host, str) and host.strip() else None
    target_model = validate_workflow_model_target(
        model,
        host=clean_host,
        allow_unverified_model=bool(allow_unverified_model),
        error_factory=lambda msg, *, error_code, remediation=None: AdvisorUsageError(
            msg, error_code=error_code, remediation=remediation
        ),
    )
    model_digest = None
    if target_model.resolved_path is not None:
        model = target_model.resolved_path.resolve()
        config_path = model / "config.json" if model.is_dir() else model
        if not config_path.is_file():
            raise AdvisorUsageError(f"Missing model config at {config_path}", error_code="MODEL_CONFIG_NOT_FOUND")
        model_digest, _ = sha256_file_with_size(config_path)
    elif target_model.catalog_entry is not None:
        model = target_model.catalog_entry["key"]
    num_cards_i = _validate_positive_int(num_cards, "num_cards")
    num_nodes_i = _validate_positive_int(num_nodes, "num_nodes")
    max_len_i = _validate_positive_int(max_model_len, "max_model_len")
    max_seqs_i = _validate_positive_int(max_num_seqs, "max_num_seqs")
    norm_stack = _normalize_stack_name(stack)
    norm_dep_mode = _normalize_deployment_mode(deployment_mode)
    eff_use_sim = _validate_use_sim(use_sim)
    norm_solve_mode = _normalize_sim_solve_mode(str(kwargs.get("sim_solve_mode", "simulation")))
    prompt_tokens_opt = _validate_optional_positive_int(kwargs.get("prompt_tokens"), "prompt_tokens")
    output_tokens_opt = _validate_optional_positive_int(kwargs.get("output_tokens"), "output_tokens")
    ttft_slo_opt = _validate_optional_positive_float(kwargs.get("ttft_slo_ms"), "ttft_slo_ms")
    tpot_slo_opt = _validate_optional_positive_float(kwargs.get("tpot_slo_ms"), "tpot_slo_ms")
    sku_prof = resolve_sku_profile(sku, sku_memory_gb=sku_memory_gb)
    _validate_role_slos(norm_dep_mode, ttft_slo_opt, tpot_slo_opt)
    _resolve_sim_scenario_tokens(max_len_i, prompt_tokens_opt, output_tokens_opt)
    quant = quant.strip().lower()
    dtype = dtype.strip().lower()
    if quant not in {"", "auto"}:
        quant = _map_quant_for_sim({}, dtype, quant)
    elif dtype not in {"", "auto"}:
        dtype = _map_quant_for_sim({}, dtype, quant)
    kv_dtype = _map_kv_dtype_for_sim(kv_dtype) or "auto"

    eff_bundle, auto_disc = _resolve_effective_calibration_bundle(
        calibration_bundle,
        sku=sku_prof.sku,
        auto_calibration=bool(auto_calibration),
        cann_version=cann_version,
        framework=norm_stack,
        calibration_data_home=calibration_data_home,
    )
    if kwargs.get("_auto_discovered_calibration") is True:
        auto_disc = True

    # Validate calibration bundle fail-closed before touching campaign disk state.
    cal_overlay = _validate_and_load_calibration_bundle(
        eff_bundle,
        sku_profile=sku_prof,
        allow_cross_sku_overlay=bool(allow_cross_sku_overlay),
        auto_discovered=auto_disc,
    )
    bundle_sha = cal_overlay.get("bundle_sha256")
    bundle_path_str = cal_overlay.get("bundle_path")

    hbm_ceiling = float(kwargs.get("hbm_safety_ceiling", _DEFAULT_HBM_SAFETY_CEILING))
    _validate_solver_hardware(sku_prof, hbm_ceiling)
    max_shards = _validate_positive_int(kwargs.get("max_shards", 512), "max_shards")
    campaign_id = kwargs.get("campaign_id")
    clean_host = host.strip() if isinstance(host, str) and host.strip() else None
    out_dir_str = str(out_dir) if out_dir is not None else None

    stages = (
        StageSpec(
            stage_id="inspect_blueprint",
            stage_order=0,
            description="Zero-tensor-I/O checkpoint header scan and canonical ModelBlueprint",
        ),
        StageSpec(
            stage_id="hbm_and_rank",
            stage_order=1,
            depends_on=("inspect_blueprint",),
            description="Canonical serving plan or infeasibility receipt",
        ),
        StageSpec(
            stage_id="launch_sheets",
            stage_order=2,
            depends_on=("hbm_and_rank",),
            description="Publish advisor_report.v1.json and verified serving-stack launch artifacts",
        ),
    )

    rank_unit_params: dict[str, Any] = {
        "model": str(model),
        "sku": sku_prof.sku,
        "sku_memory_gb": sku_prof.hbm_capacity_gib,
        "hbm_capacity_source": sku_prof.hbm_capacity_source,
        "num_cards": num_cards_i,
        "num_nodes": num_nodes_i,
        "max_model_len": max_len_i,
        "max_num_seqs": max_seqs_i,
        "dtype": dtype,
        "quant": quant,
        "kv_dtype": kv_dtype,
        "stack": norm_stack,
        "hbm_safety_ceiling": hbm_ceiling,
        "deployment_mode": norm_dep_mode,
        "use_sim": eff_use_sim,
        "sim_solve_mode": norm_solve_mode,
        "calibration_bundle_sha256": bundle_sha,
        "calibration_bundle_path": bundle_path_str,
        "calibration_bundle_auto_discovered": auto_disc,
        "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
    }
    if prompt_tokens_opt is not None:
        rank_unit_params["prompt_tokens"] = prompt_tokens_opt
    if output_tokens_opt is not None:
        rank_unit_params["output_tokens"] = output_tokens_opt
    if ttft_slo_opt is not None:
        rank_unit_params["ttft_slo_ms"] = ttft_slo_opt
    if tpot_slo_opt is not None:
        rank_unit_params["tpot_slo_ms"] = tpot_slo_opt

    launch_unit_params: dict[str, Any] = {
        "model": str(model),
        "sku": sku_prof.sku,
        "sku_memory_gb": sku_prof.hbm_capacity_gib,
        "num_cards": num_cards_i,
        "num_nodes": num_nodes_i,
        "max_model_len": max_len_i,
        "max_num_seqs": max_seqs_i,
        "stack": norm_stack,
        "out_dir": out_dir_str,
        "deployment_mode": norm_dep_mode,
        "use_sim": eff_use_sim,
        "calibration_bundle_sha256": bundle_sha,
        "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
    }

    units = (
        WorkUnitSpec(
            unit_id="u_inspect_blueprint",
            stage_id="inspect_blueprint",
            unit_order=0,
            params={
                "model": str(model),
                "host": clean_host,
                "max_shards": max_shards,
                "model_config_sha256": model_digest,
            },
            target_host=clean_host,
            max_retries=1,
        ),
        WorkUnitSpec(
            unit_id="u_hbm_and_rank",
            stage_id="hbm_and_rank",
            unit_order=1,
            upstream_unit_ids=("u_inspect_blueprint",),
            params=rank_unit_params,
            max_retries=0,
        ),
        WorkUnitSpec(
            unit_id="u_launch_sheets",
            stage_id="launch_sheets",
            unit_order=2,
            upstream_unit_ids=("u_hbm_and_rank",),
            params=launch_unit_params,
            max_retries=0,
        ),
    )

    placement_meta = _build_placement_metadata(target, force_local)
    metadata = {
        "model": str(model),
        "host": clean_host,
        "sku": sku,
        "resolved_sku": sku_prof.sku,
        "sku_memory_gb": sku_memory_gb,
        "num_cards": num_cards_i,
        "num_nodes": num_nodes_i,
        "max_model_len": max_len_i,
        "max_num_seqs": max_seqs_i,
        "dtype": dtype,
        "quant": quant,
        "kv_dtype": kv_dtype,
        "stack": norm_stack,
        "out_dir": out_dir_str,
        "hbm_safety_ceiling": hbm_ceiling,
        "max_shards": max_shards,
        "deployment_mode": norm_dep_mode,
        "use_sim": eff_use_sim,
        "sim_solve_mode": norm_solve_mode,
        "calibration_bundle": _serialize_calibration_bundle_meta(eff_bundle),
        "calibration_bundle_sha256": bundle_sha,
        "auto_calibration": bool(auto_calibration),
        "auto_discovered_calibration": auto_disc,
        "cann_version": cann_version,
        "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
        "prompt_tokens": prompt_tokens_opt,
        "output_tokens": output_tokens_opt,
        "ttft_slo_ms": ttft_slo_opt,
        "tpot_slo_ms": tpot_slo_opt,
        "target": placement_meta["target"],
        "force_local": placement_meta["force_local"],
        "placement": placement_meta,
    }
    return CampaignSpec(
        workflow_type=WORKFLOW_TYPE,
        schema_version=_WORKFLOW_SPEC_SCHEMA,
        campaign_id=campaign_id,
        env_fingerprint_id=_compute_advisor_env_fingerprint(sku_prof),
        stages=stages,
        units=units,
        metadata=metadata,
        max_failures=1,
        concurrency=1,
        oom_prune_enabled=False,
    )


def _advisor_budget_exhausted() -> UnitExecutionResult:
    message = "The advisor simulation budget expired. Retry the ranking with a longer budget."
    return UnitExecutionResult(
        state=UnitState.FAILED_RETRYABLE, failure_class=FailureClass.RETRYABLE_TRANSIENT,
        error_code="SIM_BUDGET_EXHAUSTED", message=message,
        domain_result=DomainResult(DomainVerdict.PARTIAL, ExitCode.DOMAIN_GATE_3, "SIM_BUDGET_EXHAUSTED", message),
    )


def _make_advisor_executor(
    *,
    sku_profile: SkuProfile,
    out_dir: Path | None,
    remote_runner: RemoteCheckpointRunner | None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    auto_discovered_calibration: bool = False,
    offload_decision: Any = None,
    offload_policy: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float | None = None,
    deadline: Deadline | None = None,
) -> Any:
    """[Cohesive-Pipeline] Build the 3-stage pure-CPU UnitExecutor for model-advisor campaigns."""

    def _execute(ctx: UnitContext) -> UnitExecutionResult:
        """[Cohesive-Pipeline] Execute inspect_blueprint, hbm_and_rank, or launch_sheets unit."""
        ctx.raise_if_cancelled()
        uid = ctx.unit_spec.unit_id
        params = ctx.unit_spec.params

        if uid == "u_inspect_blueprint":
            bp = inspect_model_blueprint(
                params["model"],
                host=params.get("host"),
                remote_runner=remote_runner,
                max_shards=int(params.get("max_shards", 512)),
            )
            bp_text = json.dumps(bp.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            bp_path = ctx.work_dir / "model_blueprint.v1.json"
            atomic_write_text(bp_path, bp_text, mode=0o600)
            _mirror_out_file(out_dir, "model_blueprint.v1.json", bp_text)
            art = ctx.register_artifact(
                name="model_blueprint.v1.json",
                path=bp_path,
                kind="model_blueprint",
                schema_version=MODEL_BLUEPRINT_SCHEMA,
            )
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=(art,),
                summary={
                    "model_id": bp.model_id,
                    "blueprint_sha256": bp.blueprint_sha256,
                    "architecture_family": bp.architecture.get("architecture_family"),
                    "provenance": bp.provenance,
                },
            )

        if uid == "u_hbm_and_rank":
            bp_path = _find_upstream_artifact_path(
                ctx.campaign_dir, unit_id="u_inspect_blueprint", kind="model_blueprint"
            )
            bp_dict = json.loads(bp_path.read_text(encoding="utf-8"))
            launch_model_path, _ = _normalize_launch_model_path(str(params.get("model") or ""), bp_dict)
            if bp_dict["source"]["kind"] == "catalog_config":
                launch_model_path = None
            remaining = deadline.remaining_s() if deadline is not None else None
            if remaining == 0:
                return _advisor_budget_exhausted()
            worker_timeout = _resolve_sim_worker_timeout_s(
                sim_timeout_s, world_size=int(params["num_cards"]) * int(params["num_nodes"]),
            )
            if remaining is not None:
                worker_timeout = min(worker_timeout, remaining)
            try:
                ranked = rank_parallel_strategies(
                    bp_dict,
                    sku_profile,
                    num_cards=int(params["num_cards"]),
                    num_nodes=int(params["num_nodes"]),
                    max_model_len=int(params["max_model_len"]),
                    max_num_seqs=int(params["max_num_seqs"]),
                    dtype=str(params["dtype"]),
                    quant=str(params["quant"]),
                    kv_dtype=str(params["kv_dtype"]),
                    stack=str(params["stack"]),
                    hbm_safety_ceiling=float(params["hbm_safety_ceiling"]),
                    calibration_bundle=calibration_bundle,
                    allow_cross_sku_overlay=bool(params.get("allow_cross_sku_overlay", False)),
                    deployment_mode=str(params.get("deployment_mode", "colocated")),
                    use_sim=params.get("use_sim"),
                    prompt_tokens=params.get("prompt_tokens"),
                    output_tokens=params.get("output_tokens"),
                    ttft_slo_ms=params.get("ttft_slo_ms"),
                    tpot_slo_ms=params.get("tpot_slo_ms"),
                    sim_solve_mode=str(params.get("sim_solve_mode", "simulation")),
                    model_path=launch_model_path,
                    auto_discovered_calibration=bool(
                        auto_discovered_calibration or params.get("calibration_bundle_auto_discovered", False)
                    ),
                    offload_decision=offload_decision,
                    offload_policy=offload_policy,
                    offload_remote_runner=offload_remote_runner,
                    sim_timeout_s=worker_timeout,
                    cancel_token=ctx.cancel_token,
                )
            except _SimWorkerError as exc:
                if deadline is not None and deadline.is_expired() and exc.error_code == "SIM_WORKER_TIMEOUT":
                    return _advisor_budget_exhausted()
                if exc.retryable:
                    return UnitExecutionResult(
                        state=UnitState.FAILED_RETRYABLE,
                        failure_class=FailureClass.RETRYABLE_TRANSIENT,
                        error_code=exc.error_code,
                        message=str(exc),
                    )
                raise
            if offload_decision is not None:
                raw_router_jobs = getattr(offload_decision, "resolved_jobs", 1)
                router_jobs = (
                    int(raw_router_jobs)
                    if isinstance(raw_router_jobs, int) and not isinstance(raw_router_jobs, bool) and raw_router_jobs >= 1
                    else 1
                )
                actual_workers = ranked.get("effective_sim_workers")
                eff_workers = (
                    actual_workers
                    if isinstance(actual_workers, int) and not isinstance(actual_workers, bool) and actual_workers >= 1
                    else _resolve_sim_granted_workers(offload_decision)
                )
                ranked["offload"] = {
                    "location": getattr(offload_decision, "location", "local"),
                    "target_host": getattr(offload_decision, "target_host", None),
                    "resolved_jobs": eff_workers,
                    "granted_workers": eff_workers,
                    "router_resolved_jobs": router_jobs,
                    "notice": getattr(offload_decision, "notice", None),
                    "reasons": list(getattr(offload_decision, "reasons", ())),
                }
                notice_txt = getattr(offload_decision, "notice", None)
                if notice_txt:
                    ranked["warnings"] = _dedupe_strings(ranked.get("warnings"), [str(notice_txt)])
            config_artifacts = ()
            if bp_dict["source"]["kind"] != "catalog_config" and (ranked.get("serving_plan") or ranked.get("infeasible_receipt")):
                config_path = ctx.work_dir / "reproduction" / "config.json"
                config = bp_dict["sim_config_projection"]["hf_config"]
                atomic_write_text(config_path, json.dumps(config, ensure_ascii=False, sort_keys=True), mode=0o600)
                config_artifact = ctx.register_artifact("config.json", config_path, kind="model_reproduction_config")
                config_artifacts = (config_artifact,)
                ranked["reproduction"] = {"config": str(config_path), "config_sha256": config_artifact.sha256}
                precision = ranked["requested_quantization"]
                for key, command in (("serving_plan", "repro_cmd"), ("infeasible_receipt", "suggested_cmd")):
                    if receipt := ranked.get(key):
                        ranked[key] = bind_sim_reproduction(
                            receipt, command, config_path, weight_format=precision["weight"], kv_cache_dtype=precision["kv_cache"],
                        )
            ranked_text = json.dumps(ranked, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            ranked_path = ctx.work_dir / "ranked_strategies.v1.json"
            atomic_write_text(ranked_path, ranked_text, mode=0o600)
            art = ctx.register_artifact(
                name="ranked_strategies.v1.json",
                path=ranked_path,
                kind="ranked_strategies",
                schema_version="mindie-model-advisor-ranked/1",
            )
            rec = ranked.get("recommended")
            verdict = DomainVerdict(ranked["domain_outcome"])
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE if verdict is DomainVerdict.PARTIAL else UnitState.SUCCEEDED,
                failure_class=FailureClass.RETRYABLE_TRANSIENT if verdict is DomainVerdict.PARTIAL else None,
                error_code=ranked.get("error_code"),
                artifacts=(art, *config_artifacts),
                domain_result=DomainResult(
                    verdict, ExitCode.OK if verdict is DomainVerdict.OK else ExitCode.DOMAIN_GATE_3,
                    ranked.get("error_code"), ranked["infeasible_reason"] or "",
                ),
                summary={
                    "engine_tier": ranked["engine_tier"],
                    "feasible_count": ranked["feasible_count"],
                    "infeasible_count": ranked["infeasible_count"],
                    "recommended_strategy": rec["strategy_id"] if rec else None,
                    "provenance": ranked["provenance"],
                    "offload_location": (ranked.get("offload") or {}).get("location", "local"),
                    "offload_target_host": (ranked.get("offload") or {}).get("target_host"),
                },
            )

        if uid == "u_launch_sheets":
            bp_path = _find_upstream_artifact_path(
                ctx.campaign_dir, unit_id="u_inspect_blueprint", kind="model_blueprint"
            )
            ranked_path = _find_upstream_artifact_path(
                ctx.campaign_dir, unit_id="u_hbm_and_rank", kind="ranked_strategies"
            )
            bp_dict = json.loads(bp_path.read_text(encoding="utf-8"))
            ranked = json.loads(ranked_path.read_text(encoding="utf-8"))
            launch_model_path, target_model_host = _normalize_launch_model_path(
                str(params["model"]), bp_dict
            )
            rec = ranked.get("recommended")
            engine_tier = ranked["engine_tier"]
            provenance = ranked["provenance"]
            dep_mode = ranked["deployment_mode"]
            if "domain_outcome" not in ranked:
                raise AdvisorUsageError("The saved ranking predates canonical serving receipts.",
                                        error_code="SIM_RANKING_INVALID")
            report_feasible = ranked["feasible"]
            infeasible_reason = ranked["infeasible_reason"]
            artifacts = []
            written_script_files: list[str] = []
            launch_mode_supported = dep_mode in _LAUNCH_DEPLOYMENT_MODES
            sheets = (
                render_launch_sheets(ranked.get("sim_launch_config")) if report_feasible and launch_mode_supported else {}
            )
            for sheet in sheets.values():
                for filename, script in sheet["artifacts"].items():
                    path = ctx.work_dir / filename
                    atomic_write_text(path, script, mode=0o755)
                    _mirror_out_file(out_dir, filename, script, mode=0o755)
                    written_script_files.append(filename)
                    artifacts.append(ctx.register_artifact(name=filename, path=path, kind="launch_sheet"))

            cal_overlay = ranked.get("calibration_overlay")
            if not isinstance(cal_overlay, Mapping):
                cal_overlay = _empty_calibration_overlay(sku_profile.sku)
            report_warnings = _dedupe_strings(
                bp_dict.get("warnings"),
                sku_profile.warnings,
                ranked.get("warnings"),
                cal_overlay.get("warnings"),
            )
            report: dict[str, Any] = {
                **{key: ranked[key] for key in _SOLVE_RECEIPT_FIELDS if key in ranked},
                "schema": ADVISOR_REPORT_SCHEMA,
                "engine_tier": engine_tier,
                "provenance": provenance,
                "deployment_mode": dep_mode,
                "feasible": report_feasible,
                "infeasible_reason": infeasible_reason,
                "dev_zero_ctx_verified": ranked.get("dev_zero_ctx_verified") is True,
                "confidence_note": ranked["confidence_note"],
                "primary_stack": str(params["stack"]),
                "model": {
                    "model_id": bp_dict.get("model_id"),
                    "blueprint_sha256": bp_dict.get("blueprint_sha256"),
                    "architecture_family": (bp_dict.get("architecture") or {}).get("architecture_family"),
                    "quantization_recipe": (bp_dict.get("quantization") or {}).get("recipe"),
                    "inspection_mode": (bp_dict.get("source") or {}).get("inspection_mode"),
                    "wire_transfer_bytes": (bp_dict.get("source") or {}).get("wire_transfer_bytes", 0),
                    "model_path": launch_model_path,
                    "host": target_model_host,
                },
                "hardware": sku_profile.to_dict(),
                "cluster": {
                    "num_cards": int(params["num_cards"]),
                    "num_nodes": int(params["num_nodes"]),
                    "world_size": int(ranked["world_size"]),
                },
                "checkpoint_verified": ranked["checkpoint_verified"],
                "mode": ranked["mode"],
                "modeled_target": ranked["modeled_target"],
                "accelerator_use": ranked["accelerator_use"],
                "requested_quantization": ranked["requested_quantization"],
                "reproduction": ranked.get("reproduction"),
                "workload": {
                    "max_model_len": int(params["max_model_len"]),
                    "max_num_seqs": int(params["max_num_seqs"]),
                    "deployment_mode": dep_mode,
                },
                "calibration_overlay": dict(cal_overlay),
                "offload": ranked.get("offload"),
                "sim_causal_ranking": ranked.get("sim_causal_ranking"),
                "evaluated_count": ranked["evaluated_count"],
                "feasible_count": 0 if not report_feasible else ranked["feasible_count"],
                "infeasible_count": ranked["infeasible_count"],
                "recommended": rec,
                "feasible_strategies": [] if not report_feasible else list(ranked.get("feasible_strategies") or [])[:8],
                "launch_sheets": sheets,
                "launch_skipped_reason": (
                    infeasible_reason if not report_feasible else None if launch_mode_supported else "standalone_pd_role"
                ),
                "warnings": report_warnings,
            }
            report_text = _bound_advisor_report_under_64k(report)
            report_path = ctx.work_dir / "advisor_report.v1.json"
            atomic_write_text(report_path, report_text, mode=0o600)
            _mirror_out_file(out_dir, "advisor_report.v1.json", report_text)
            artifacts.append(
                ctx.register_artifact(
                    name="advisor_report.v1.json",
                    path=report_path,
                    kind="advisor_report",
                    schema_version=ADVISOR_REPORT_SCHEMA,
                )
            )
            verdict = DomainVerdict(ranked["domain_outcome"])
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=tuple(artifacts),
                domain_result=DomainResult(
                    verdict, ExitCode.OK if verdict is DomainVerdict.OK else ExitCode.DOMAIN_GATE_3,
                    ranked.get("error_code"), infeasible_reason or "",
                ),
                summary={
                    "engine_tier": engine_tier,
                    "feasible": report_feasible,
                    "infeasible_reason": infeasible_reason,
                    "recommended": rec["strategy_id"] if rec else None,
                    "feasible_count": 0 if not report_feasible else ranked["feasible_count"],
                    "provenance": provenance,
                    "launch_script_files": written_script_files,
                    "offload": ranked.get("offload"),
                    "report_bytes": len(report_text.encode("utf-8")),
                },
            )

        raise ValueError(f"Unknown model-advisor work unit: {uid!r}")

    return _execute


def _resolve_out_dir_and_options(
    out_dir: Path | str | None,
    options: WorkflowRunOptions | None,
) -> tuple[Path | None, WorkflowRunOptions]:
    from mindie_agent.integrations.context import guard_resource_write

    if out_dir is not None:
        guard_resource_write(out_dir)
    if options is not None and options.out_path is not None:
        guard_resource_write(options.out_path)
    opts = options if options is not None else WorkflowRunOptions()
    resolved_out: Path | None = Path(out_dir) if out_dir is not None else None
    if resolved_out is None and opts.out_path is not None:
        candidate = Path(opts.out_path)
        if candidate.suffix.lower() != ".json":
            resolved_out = candidate
            opts = replace(opts, out_path=candidate / "summary.json")
    elif resolved_out is not None and opts.out_path is not None:
        candidate = Path(opts.out_path)
        if candidate == resolved_out and candidate.suffix.lower() != ".json":
            opts = replace(opts, out_path=resolved_out / "summary.json")
    return resolved_out, opts


def run_model_advisor(
    *,
    model: str | Path,
    host: str | None = None,
    sku: str = "Ascend910B4-1",
    sku_memory_gb: float | None = None,
    num_cards: int = 8,
    num_nodes: int = 1,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    dtype: str = "auto",
    quant: str = "auto",
    kv_dtype: str = "auto",
    stack: str | None = None,
    out_dir: Path | str | None = None,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    remote_runner: RemoteCheckpointRunner | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    deployment_mode: str = "colocated",
    use_sim: bool | None = None,
    auto_calibration: bool = True,
    cann_version: str | None = None,
    calibration_data_home: Path | str | None = None,
    target: str = "auto",
    force_local: bool = False,
    allow_unverified_model: bool = False,
    offload_machines: Any = None,
    local_probe: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float | None = None,
    **kwargs: Any,
) -> CampaignSummary:
    """Run Workflow 4 (`model-advisor`) end-to-end through `CampaignKernel`."""
    resolved_out, opts = _resolve_out_dir_and_options(out_dir, options)
    eff_allow_cross = bool(allow_cross_sku_overlay or opts.allow_cross_sku_overlay)
    sku_prof = resolve_sku_profile(sku, sku_memory_gb=sku_memory_gb)
    norm_stack = _normalize_stack_name(stack)
    eff_use_sim = _validate_use_sim(use_sim)

    eff_bundle, auto_disc = _resolve_effective_calibration_bundle(
        calibration_bundle,
        sku=sku_prof.sku,
        auto_calibration=bool(auto_calibration),
        cann_version=cann_version,
        framework=norm_stack,
        calibration_data_home=calibration_data_home,
    )

    spec = build_model_advisor_campaign_spec(
        model=model,
        host=host,
        sku=sku,
        sku_memory_gb=sku_memory_gb,
        num_cards=num_cards,
        num_nodes=num_nodes,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        dtype=dtype,
        quant=quant,
        kv_dtype=kv_dtype,
        stack=stack,
        out_dir=resolved_out,
        calibration_bundle=eff_bundle,
        allow_cross_sku_overlay=eff_allow_cross,
        deployment_mode=deployment_mode,
        use_sim=eff_use_sim,
        auto_calibration=False,
        cann_version=cann_version,
        calibration_data_home=calibration_data_home,
        target=target,
        force_local=force_local,
        allow_unverified_model=bool(allow_unverified_model),
        _auto_discovered_calibration=auto_disc,
        campaign_id=opts.campaign_id,
        **kwargs,
    )

    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
    if opts.dry_run:
        return active_kernel.preview(spec, opts)
    if opts.resume:
        active_kernel.preview(spec, opts)
    budget_s = _validate_optional_positive_float(kwargs.get("budget_s"), "budget_s")
    deadline = Deadline.from_timeout(budget_s) if budget_s is not None else None

    offload_policy: Any = None
    offload_decision: Any = None
    if not opts.dry_run:
        from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
        from mindie_agent.offload.router import route_workload

        offload_policy = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="workflow",
            command_name="model-advisor",
            target=str(target or "auto"),
            force_local=bool(force_local),
            work_units=4,
            requested_jobs=opts.workers,
            outer_timeout_s=max(
                _resolve_sim_worker_timeout_s(sim_timeout_s, world_size=num_cards * num_nodes) + 15.0, 30.0,
            ),
        )
        offload_decision = route_workload(
            offload_policy,
            local_probe=local_probe,
            machines=offload_machines,
        )

    executor = _make_advisor_executor(
        sku_profile=sku_prof,
        out_dir=resolved_out,
        remote_runner=remote_runner,
        calibration_bundle=eff_bundle,
        auto_discovered_calibration=auto_disc,
        offload_decision=offload_decision,
        offload_policy=offload_policy,
        offload_remote_runner=offload_remote_runner,
        sim_timeout_s=sim_timeout_s, deadline=deadline,
    )
    return active_kernel.run(spec, executor, options=opts)


def resume_model_advisor(
    campaign_id: str,
    *,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    remote_runner: RemoteCheckpointRunner | None = None,
    **kwargs: Any,
) -> CampaignSummary:
    """Resume a previously created `model-advisor` campaign with zero duplicate execution."""
    opts = options if options is not None else WorkflowRunOptions()
    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
    state_root = resolve_campaigns_root(opts.state_dir) if opts.state_dir is not None else active_kernel.state_dir
    cdir = state_root / campaign_id

    snap = inspect_campaign(cdir, include_attempts=False)
    if snap is None:
        raise CampaignNotFoundError(campaign_id, cdir)
    camp = snap["campaign"]
    wf_val = str(camp.get("workflow_type") or "")
    if wf_val != WORKFLOW_TYPE.value:
        raise AdvisorUsageError(
            f"Campaign {campaign_id!r} has workflow_type={wf_val!r}, expected {WORKFLOW_TYPE.value!r}",
            error_code="WORKFLOW_TYPE_MISMATCH",
        )

    meta = _sealed_resume_metadata(
        camp, "model", "sku", "resolved_sku", "sku_memory_gb", "deployment_mode", "num_cards", "num_nodes",
        "max_model_len", "max_num_seqs", "dtype", "quant", "kv_dtype", "stack", "hbm_safety_ceiling",
        "max_shards", "sim_solve_mode", "use_sim",
    )
    if (
        any(not isinstance(meta[key], str) or not meta[key].strip()
            for key in ("model", "sku", "resolved_sku", "deployment_mode", "stack"))
        or any(type(meta[key]) is not int or meta[key] <= 0
               for key in ("num_cards", "num_nodes", "max_model_len", "max_num_seqs", "max_shards"))
        or meta["deployment_mode"] not in _VALID_DEPLOYMENT_MODES
        or meta["resolved_sku"].lower() in {"auto", "unknown"}
    ):
        raise CampaignSpecMismatchError(
            campaign_id, "invalid resolved advisor identity or geometry", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )
    try:
        sealed_sku = resolve_sku_profile(meta["sku"], sku_memory_gb=meta["sku_memory_gb"]).sku
    except AdvisorUsageError as exc:
        raise CampaignSpecMismatchError(
            campaign_id, "invalid sealed advisor SKU", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        ) from exc
    if sealed_sku != meta["resolved_sku"]:
        raise CampaignSpecMismatchError(
            campaign_id, "advisor SKU does not match the sealed identity", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )
    out_dir_val = kwargs.get("out_dir", meta.get("out_dir"))
    cal_bundle_val = (
        kwargs["calibration_bundle"]
        if "calibration_bundle" in kwargs
        else meta.get("calibration_bundle")
    )
    allow_cross_val = bool(
        kwargs.get(
            "allow_cross_sku_overlay",
            meta.get("allow_cross_sku_overlay", False),
        )
        or opts.allow_cross_sku_overlay
    )
    dep_mode_val = _normalize_deployment_mode(kwargs.get("deployment_mode", meta["deployment_mode"]))
    if dep_mode_val != meta["deployment_mode"]:
        raise CampaignSpecMismatchError(campaign_id, "deployment mode differs from the sealed campaign")
    use_sim_val = kwargs["use_sim"] if "use_sim" in kwargs else meta.get("use_sim")
    extra_kw: dict[str, Any] = {
        "hbm_safety_ceiling": float(meta["hbm_safety_ceiling"]),
        "max_shards": meta["max_shards"],
        "sim_solve_mode": str(kwargs.get("sim_solve_mode", meta["sim_solve_mode"])),
    }
    for opt_key in ("prompt_tokens", "output_tokens", "ttft_slo_ms", "tpot_slo_ms"):
        val = kwargs.get(opt_key, meta.get(opt_key))
        if val is not None:
            extra_kw[opt_key] = val
    for rt_key in (
        "offload_machines",
        "local_probe",
        "offload_remote_runner",
        "sim_timeout_s",
        "budget_s",
        "calibration_data_home",
    ):
        if rt_key in kwargs:
            extra_kw[rt_key] = kwargs[rt_key]

    explicit_target = (
        kwargs["target"]
        if ("target" in kwargs and kwargs["target"] is not None)
        else None
    )
    explicit_force_local = (
        kwargs["force_local"]
        if ("force_local" in kwargs and kwargs["force_local"] is not None)
        else None
    )
    eff_target, eff_force_local = _resolve_resume_placement(
        meta,
        target=explicit_target,
        force_local=explicit_force_local,
    )

    resume_opts = replace(
        opts,
        campaign_id=campaign_id,
        resume=True,
        state_dir=state_root,
    )
    return run_model_advisor(
        model=kwargs.get("model", meta["model"]),
        host=kwargs.get("host", meta.get("host")),
        sku=kwargs.get("sku", meta["sku"]),
        sku_memory_gb=kwargs.get("sku_memory_gb", meta["sku_memory_gb"]),
        num_cards=kwargs.get("num_cards", meta["num_cards"]),
        num_nodes=kwargs.get("num_nodes", meta["num_nodes"]),
        max_model_len=kwargs.get("max_model_len", meta["max_model_len"]),
        max_num_seqs=kwargs.get("max_num_seqs", meta["max_num_seqs"]),
        dtype=kwargs.get("dtype", meta["dtype"]),
        quant=kwargs.get("quant", meta["quant"]),
        kv_dtype=kwargs.get("kv_dtype", meta["kv_dtype"]),
        stack=kwargs.get("stack", meta["stack"]),
        out_dir=out_dir_val,
        options=resume_opts,
        kernel=active_kernel,
        remote_runner=remote_runner,
        calibration_bundle=cal_bundle_val,
        allow_cross_sku_overlay=allow_cross_val,
        deployment_mode=dep_mode_val,
        use_sim=use_sim_val,
        auto_calibration=bool(kwargs.get("auto_calibration", meta.get("auto_calibration", True))),
        cann_version=kwargs.get("cann_version", meta.get("cann_version")),
        target=eff_target,
        force_local=eff_force_local,
        **extra_kw,
    )


def _registry_runner(options: WorkflowRunOptions, params: Mapping[str, Any]) -> CampaignSummary:
    if options.resume and options.campaign_id and "model" not in params:
        res_kw: dict[str, Any] = {}
        for key in (
            "out_dir",
            "calibration_bundle",
            "allow_cross_sku_overlay",
            "deployment_mode",
            "use_sim",
            "auto_calibration",
            "cann_version",
            "target",
            "force_local",
            "offload_machines",
            "local_probe",
            "offload_remote_runner",
            "sim_timeout_s",
        ):
            if key in params and params[key] is not None:
                res_kw[key] = params[key]
        return resume_model_advisor(options.campaign_id, options=options, **res_kw)
    extra_kw: dict[str, Any] = {}
    for key in ("prompt_tokens", "output_tokens", "ttft_slo_ms", "tpot_slo_ms", "sim_solve_mode"):
        if params.get(key) is not None:
            extra_kw[key] = params[key]
    raw_sku = params.get("sku")
    if not isinstance(raw_sku, str) or not raw_sku.strip():
        raise AdvisorUsageError(
            "model_advisor requires an explicit non-empty 'sku' parameter.",
            error_code="INVALID_ARGUMENTS",
        )
    return run_model_advisor(
        model=params["model"],
        host=params.get("host"),
        sku=raw_sku.strip(),
        sku_memory_gb=params.get("sku_memory_gb"),
        num_cards=int(params.get("num_cards", 8)),
        num_nodes=int(params.get("num_nodes", 1)),
        max_model_len=int(params.get("max_model_len", 4096)),
        max_num_seqs=int(params.get("max_num_seqs", 64)),
        dtype=str(params.get("dtype", "auto")),
        quant=str(params.get("quant", "auto")),
        kv_dtype=str(params.get("kv_dtype", "auto")),
        stack=str(params["stack"]) if "stack" in params else None,
        out_dir=params.get("out_dir"),
        options=options,
        remote_runner=params.get("remote_runner"),
        calibration_bundle=params.get("calibration_bundle"),
        allow_cross_sku_overlay=bool(
            params.get("allow_cross_sku_overlay", options.allow_cross_sku_overlay)
        ),
        deployment_mode=str(params.get("deployment_mode", "colocated")),
        use_sim=params.get("use_sim"),
        auto_calibration=bool(params.get("auto_calibration", True)),
        cann_version=params.get("cann_version"),
        target=str(params.get("target", "auto")),
        force_local=bool(params.get("force_local", False)),
        **extra_kw,
    )


DEFAULT_WORKFLOW_REGISTRY.register(WORKFLOW_TYPE, _registry_runner)


def _run_sim_rank_worker_cli(argv: list[str]) -> int:
    """Isolated/remote worker entry point for bounded causal simulation ranking."""
    req_doc: dict[str, Any]
    resp_path: Path | None = None
    if len(argv) == 3 and argv[0] == "--_sim-rank-worker":
        req_doc = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        resp_path = Path(argv[2])
    elif len(argv) >= 2 and argv[0] == "--_sim-rank-worker-b64":
        req_doc = json.loads(base64.b64decode("".join(argv[1:])).decode("utf-8"))
    else:
        sys.stderr.write("Usage: model_advisor --_sim-rank-worker <req.json> <resp.json>\n")
        return 2

    out_doc: dict[str, Any]
    try:
        sim_bridge = _load_sim_bridge()
        sim_bridge.assert_dev_zero_ctx()
        sim_kw = dict(req_doc.get("sim_kwargs") or {})
        if "granted_workers" in sim_kw and sim_kw["granted_workers"] is not None:
            sim_kw["granted_workers"] = _resolve_sim_granted_workers(
                granted_workers=sim_kw["granted_workers"]
            )
        with contextlib.ExitStack() as stack:
            cal_stage = req_doc.get("calibration_bundle_stage")
            if isinstance(cal_stage, Mapping):
                stage_tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="mindie-cal-stage-")))
                effective_cal_bundle: Any = str(_extract_calibration_bundle_stage(cal_stage, stage_tmp))
            else:
                effective_cal_bundle = req_doc.get("calibration_bundle")
            if cap := req_doc.get("memory_cap_bytes"):
                effective_cal_bundle = {"device_memory_cap_bytes": cap, "calibration_bundle": effective_cal_bundle}
            runtime_binding = req_doc.get("runtime_binding")
            if "max_model_len" in req_doc:
                runtime_binding = {"max_model_len": req_doc["max_model_len"], **(runtime_binding or {})}
            result = sim_bridge.rank_sim_advisor_strategies(
                req_doc["model"] if "model" in req_doc else req_doc["blueprint"],
                sku=str(req_doc["sku"]),
                deployment_mode=str(req_doc["deployment_mode"]),
                stack=str(req_doc["stack"]),
                calibration_bundle=effective_cal_bundle,
                allow_cross_sku_overlay=bool(req_doc.get("allow_cross_sku_overlay", False)),
                stack_representable_only=bool(req_doc.get("stack_representable_only", False)),
                render_launch=bool(req_doc.get("render_launch", True)),
                runtime_binding=runtime_binding,
                **sim_kw,
            )
            if req_doc.get("memory_cap_bytes"):
                overlay = result["calibration_overlay"]
                if not overlay["bundle_sha256"] or not (
                    overlay["applied_overrides"] or effective_cal_bundle["calibration_bundle"]
                    and "calibration_overlay_no_applicable_parameters" not in overlay["warnings"]
                ):
                    overlay["applied"] = False
                    result["provenance"] = result["solve"]["provenance"] = _PROVENANCE_SIM_BASELINE
        out_doc = {"ok": True, "result": result}
    except Exception as exc:
        fields = serialize_worker_error(exc)
        if isinstance(exc, CalibrationSkuMismatchError):
            fields["bundle_sku"] = exc.bundle_sku
        out_doc = {"ok": False, "error": fields}

    encoded = json.dumps(out_doc, ensure_ascii=False, separators=(",", ":"))
    if resp_path is not None:
        resp_path.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_sim_rank_worker_cli(sys.argv[1:]))
