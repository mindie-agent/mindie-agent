# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workflow 4 (`model-advisor`): pure-CPU blueprint, HBM budget, causal sim & launch sheets.

[Role] Inspects local or remote SSH model checkpoints via `check.checkpoint.scan_checkpoint_headers`
(0 tensor-payload I/O, <200 KiB wire cap), builds canonical `ModelBlueprint` (`mindie-model-blueprint/1`),
computes exact per-rank HBM attribution (<= 0.90 hard filter), auto-upgrades from analytical
roofline ranking to causal `mindie_sim` ranking via lazy `bridges.sim_bridge` (auto-discovering
read-only `$MINDIE_DATA_HOME/calibrations/` bundles and routing heavy simulation via `offload.router`
with bounded child-process isolation), and emits `<64 KiB` `advisor_report.v1.json` plus
version-annotated `vllm-ascend` / `MindIE-LLM` / `SGLang` launch sheets via `CampaignKernel`.
[Invariants]
- Strictly zero direct `torch`, `torch_npu`, `safetensors`, or `mindie_sim` imports (CPU-only, 0 NPU leases).
- Lazily imports `mindie_profiler.abi.hardware_presets`, `mindie_agent.integrations.{sim_bridge,engines}`, and
  `mindie_agent.offload.{api,router,executor}` inside `def` only.
- NEVER writes to package `_data/`; calibration bundles are applied read-only in memory.
- Unrecognized SKUs without `--sku-memory-gb` and mismatched calibration SKUs without `--allow-cross-sku-overlay`
  fail closed with `ExitCode.USAGE_ERROR` (2).
- Every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Pure-CPU pipeline with bounded worker timeout (`MINDIE_WORKFLOW_SIM_TIMEOUT_S`, default 60s);
persistence serialized by `CampaignKernel` `campaign.lock`.
[Side-Effect Policy] Zero disk writes on import, `--dry-run`, or usage/SKU validation errors; artifacts written
atomically under `<state_dir>/<campaign_id>/` and optional `--out` directory.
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
import shlex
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
from mindie_agent.contracts.ascend_topology import is_a3_tp_width
from mindie_agent.core.api import Deadline
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.result import rehydrate_worker_error, serialize_worker_error
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    CalibrationSkuMismatchError,
    CampaignError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignSummary,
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
    inspect_campaign,
    resolve_campaigns_root,
    validate_workflow_model_target,
)

_LOGGER = logging.getLogger(__name__)
_DEFAULT_SIM_WORKER_TIMEOUT_S: float = 60.0

__all__ = (
    "ADVISOR_REPORT_SCHEMA",
    "MODEL_BLUEPRINT_SCHEMA",
    "WORKFLOW_TYPE",
    "AdvisorUsageError",
    "SkuProfile",
    "build_model_advisor_campaign_spec",
    "compute_hbm_budget",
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
_PROVENANCE_PHASE_A: str = "analytical-hbm-roofline"
_PROVENANCE_SIM_BASELINE: str = "sim-builtin-baseline"
_ENGINE_TIER_PHASE_A: str = "phase_a_analytical"
_ENGINE_TIER_PHASE_B: str = "phase_b_sim_causal"
_ENGINE_TIER_PHASE_B_INFEASIBLE: str = "phase_b_sim_infeasible"
_PD_PREFILL_PORT: int = 8000
_PD_DECODE_PORT: int = 8001
_PD_PREFILL_DP_RPC_PORT: int = 13345
_PD_DECODE_DP_RPC_PORT: int = 13346
_PD_PREFILL_HCCL_BASE_PORT: int = 29500
_PD_DECODE_HCCL_BASE_PORT: int = 29600
_PD_PREFILL_KV_PORT: int = 20001
_PD_DECODE_KV_PORT: int = 20002
_VALID_DEPLOYMENT_MODES: frozenset[str] = frozenset(
    {"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"}
)
_VALID_SIM_SOLVE_MODES: frozenset[str] = frozenset({"simulation", "modeling"})
_DEFAULT_TPOT_SLO_MS: float = 50.0
_DEFAULT_TTFT_SLO_MS: float = 2000.0
_MAX_SIM_GRANTED_WORKERS: int = 32
_REMOTE_B64_ARG_CHUNK_BYTES: int = 65_536
_MAX_REMOTE_PAYLOAD_B64_BYTES: int = 1_500_000
_GIB: float = float(1024**3)
_DEFAULT_HBM_SAFETY_CEILING: float = 0.90
_SUPPORTED_STACKS: frozenset[str] = frozenset({"vllm-ascend", "mindie-llm", "sglang"})
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")

_KV_DTYPE_BPE: Mapping[str, tuple[float, bool]] = MappingProxyType(
    {
        "bf16": (2.0, False),
        "bfloat16": (2.0, False),
        "fp16": (2.0, False),
        "float16": (2.0, False),
        "fp32": (4.0, False),
        "float32": (4.0, False),
        "int8": (1.0, True),
        "c8": (1.0, True),
        "fp8": (1.0, True),
        "fp8_e4m3": (1.0, True),
        "fp8_e5m2": (1.0, True),
        "mxfp8": (1.0, True),
    }
)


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "architecture": self.architecture,
            "hbm_capacity_gib": self.hbm_capacity_gib,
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


def _normalize_stack_name(stack: str) -> str:
    cleaned = stack.strip().lower() if isinstance(stack, str) else ""
    if cleaned in ("vllm", "vllm-ascend", "vllm_ascend"):
        return "vllm-ascend"
    if cleaned in ("mindie", "mindie-llm", "mindie_llm"):
        return "mindie-llm"
    if cleaned == "sglang":
        return "sglang"
    raise AdvisorUsageError(
        f"Unsupported stack {stack!r}; expected one of vllm-ascend, MindIE-LLM, SGLang.",
        error_code="INVALID_STACK",
    )


def resolve_sku_profile(
    sku: str,
    *,
    sku_memory_gb: float | None = None,
) -> SkuProfile:
    """Resolve calibrated preset peaks and per-die HBM capacity with strict provenance."""
    if not isinstance(sku, str) or not sku.strip():
        raise AdvisorUsageError(
            "Target --sku must be a non-empty Ascend SKU or alias.",
            error_code="MISSING_SKU",
        )
    from mindie_agent.integrations.sim_adapter import list_sim_hardware_skus
    from mindie_agent.workflows.model_ceiling import (
        CeilingUsageError,
        _materialized_workflow_hardware,
        _resolve_hardware_target,
    )

    override_gib = _validate_optional_memory_gb(sku_memory_gb)
    raw_sku = sku.strip()
    try:
        canonical_sku, topology = _resolve_hardware_target(raw_sku)
    except CeilingUsageError:
        canonical_sku, topology = None, None
    if canonical_sku is not None:
        default_topology = next(
            row["default_topology_preset"] for row in list_sim_hardware_skus()
            if row["sku"] == canonical_sku
        )
        topology = topology or default_topology
        hw = _materialized_workflow_hardware(canonical_sku, topology)
        device = hw["device"]
        channels = hw["transfer_channels"]
        return SkuProfile(
            sku=canonical_sku,
            architecture=hw["architecture"],
            hbm_capacity_gib=override_gib or device["memory_bytes"] / _GIB,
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
            f"Unrecognized hardware SKU {raw_sku!r}; refusing to fabricate uncalibrated hardware parameters.",
            error_code="UNRECOGNIZED_SKU_MEMORY_REQUIRED",
            remediation=(
                "Pass a known Ascend SKU (e.g. Ascend910B4, Ascend910B4-1, Ascend910_9392, "
                "Ascend950DT_9582) or provide explicit --sku-memory-gb <GiB>."
            ),
        )

    return SkuProfile(
        sku=raw_sku,
        architecture="custom",
        hbm_capacity_gib=override_gib,
        hbm_capacity_source="user_override(--sku-memory-gb)",
        hbm_bytes_per_s=None,
        vector_ops_per_s=None,
        l2_bytes_per_die=None,
        dies_per_package=1,
        compute_peaks=MappingProxyType({}),
        topology_preset=None,
        calibrated=False,
        warnings=(
            "unrecognized_sku_no_calibrated_compute_peaks: HBM attribution honors --sku-memory-gb; "
            "roofline compute/bandwidth metrics omitted rather than fabricated.",
        ),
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
    from mindie_agent.workflows.model_ceiling import _sim_case_report

    model = case["model"]
    facts = model["catalog_facts"]
    memory = _sim_case_report(case, "inspect")["memory"]
    total_params = int(facts["parameter_count_body"])
    resident_bytes = int(memory["weights_bytes_per_stage_rank"][0])
    scale_bytes = int(memory["weights_quant_metadata_bytes_per_stage_rank"][0])
    inactive = sum(
        3 * model["hidden_size"] * p["moe_intermediate_size"] * (p["num_experts"] - p["top_k"])
        for p in model["layer_plans"] if p["num_experts"]
    )
    return {
        "total_params": total_params,
        "active_params_per_token": max(1, total_params - inactive),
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

    from mindie_agent.integrations.sim_adapter import list_sim_catalog_model_identities, load_catalog_config

    raw = str(model)
    path = Path(raw).expanduser()
    if host or isinstance(model, Path) or path.exists() or any(sep in raw for sep in ("/", "\\", ":")) or raw.endswith(".json"):
        return scan_checkpoint_headers(model, host=host, remote_runner=remote_runner, max_shards=max_shards)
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


def _project_rank_weights(
    bp: Mapping[str, Any], recipe: str | None, *, tp: int, pp: int, ep: int, dp: int,
) -> tuple[float, int]:
    from mindie_agent.workflows.model_ceiling import _sim_case_report

    projection = bp["sim_config_projection"]
    case = _compose_advisor_case(
        projection.get("catalog_model") or projection["hf_config"],
        tp=tp, pp=pp, ep=ep, dp=dp, quant=recipe,
    )
    weights = _sim_case_report(case, "inspect")["memory"]["weights_bytes_per_stage_rank"]
    stage = max(range(len(weights)), key=weights.__getitem__)
    return weights[stage], stage


def _resolve_kv_bytes(kv_dtype: str, checkpoint_dtype: str) -> tuple[str, float, bool]:
    raw = kv_dtype.strip().lower() if isinstance(kv_dtype, str) and kv_dtype.strip() else "auto"
    if raw == "auto":
        raw = checkpoint_dtype
    if raw in _KV_DTYPE_BPE:
        bpe, is_quant = _KV_DTYPE_BPE[raw]
        return raw, bpe, is_quant
    raise AdvisorUsageError(
        f"Unsupported --kv-dtype {kv_dtype!r}; supported: auto, bf16, fp16, int8, fp8_e4m3, mxfp8.",
        error_code="INVALID_KV_DTYPE",
    )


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


def compute_hbm_budget(
    blueprint: ModelBlueprint | Mapping[str, Any],
    sku_profile: SkuProfile,
    *,
    tp: int,
    pp: int,
    ep: int,
    dp: int,
    cp: int = 1,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    dtype: str = "auto",
    quant: str = "auto",
    kv_dtype: str = "auto",
    hbm_safety_ceiling: float = _DEFAULT_HBM_SAFETY_CEILING,
    role: str = "colocated",
    mtp_tokens: int = 0,
    enforce_eager: bool = False,
    block_size: int = 128,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Compute exact worst-case per-rank HBM attribution and <= 0.90 feasibility filter."""
    bp = _blueprint_dict(blueprint)
    arch = _validated_blueprint_architecture(bp)
    attn = arch["attention"]
    moe = arch.get("moe")
    by_cat = (bp.get("weight_accounting") or {}).get("by_category")
    if not isinstance(by_cat, Mapping) or not by_cat:
        raise AdvisorUsageError("Blueprint has no weight accounting", error_code="INVALID_MODEL_EVIDENCE")

    tp = max(1, int(tp))
    pp = max(1, int(pp))
    ep = max(1, int(ep))
    dp = max(1, int(dp))
    cp = max(1, int(cp))
    n_layers = arch["num_hidden_layers"]
    hidden = arch["hidden_size"]
    vocab = arch["vocab_size"]
    inter = arch["intermediate_size"]
    n_kv = attn["num_key_value_heads"]
    head_dim = attn["head_dim"]

    eff_recipe, overridden = _target_weight_recipe(bp, dtype, quant)
    checkpoint_kv = bp["quantization"].get("kv_dtype")
    if not isinstance(checkpoint_kv, str) or checkpoint_kv not in _KV_DTYPE_BPE:
        raise AdvisorUsageError("Blueprint has no supported resolved KV dtype", error_code="INVALID_MODEL_EVIDENCE")
    kv_name, kv_bpe, kv_is_quant = _resolve_kv_bytes(kv_dtype, checkpoint_kv)
    config_only = (bp.get("source") or {}).get("inspection_mode") == "config_only"
    weight_projection = "exact_header_bytes"
    if config_only:
        weight_projection = "config_only_theoretical"
    if overridden:
        weight_projection = "re_quantized_hypothetical"
    model_projection = bp.get("sim_config_projection") or {}
    representable_tp = math.gcd(attn["num_attention_heads"], tp)
    if overridden and not (model_projection.get("catalog_model") or model_projection.get("hf_config")):
        raise AdvisorUsageError("Weight override requires a model projection", error_code="INVALID_MODEL_EVIDENCE")
    if (config_only and model_projection.get("catalog_model")) or overridden:
        target = _map_quant_for_sim(bp, dtype, quant) if overridden else None
        worst_stage_weight_b, worst_stage_idx = _project_rank_weights(
            bp, target, tp=representable_tp, pp=pp, ep=ep, dp=dp * tp // representable_tp,
        )
    else:
        embed_b = int((by_cat.get("embedding") or {}).get("bytes") or 0)
        lm_head_b = int((by_cat.get("lm_head") or {}).get("bytes") or 0)
        attn_b = int((by_cat.get("attn_projections") or {}).get("bytes") or 0)
        lin_b = int((by_cat.get("linear_attn") or {}).get("bytes") or 0)
        ffn_b = int((by_cat.get("ffn_dense") or {}).get("bytes") or 0)
        routed_b = int((by_cat.get("moe_routed_experts") or {}).get("bytes") or 0)
        shared_b = int((by_cat.get("moe_shared_experts") or {}).get("bytes") or 0)
        gate_norm_b = int((by_cat.get("moe_gate_and_norms") or {}).get("bytes") or 0)
        mtp_b = int((by_cat.get("mtp") or {}).get("bytes") or 0)
        unclass_b = int((by_cat.get("unclassified") or {}).get("bytes") or 0)

        scales_entry = by_cat.get("quant_scales") or {}
        scale_total_b = scales_entry.get("bytes", 0)
        scale_by_parent = scales_entry.get("by_parent", {})
        if (
            type(scale_total_b) is not int or scale_total_b < 0
            or not isinstance(scale_by_parent, Mapping)
            or any(parent not in by_cat or parent in {"quant_scales", "unclassified"} or type(size) is not int or size < 0
                   for parent, size in scale_by_parent.items())
            or sum(scale_by_parent.values()) != scale_total_b
        ):
            raise AdvisorUsageError(
                "Quantization scale bytes do not reconcile to their checkpoint parent categories",
                error_code="INVALID_SCALE_ATTRIBUTION",
            )
        embed_b += scale_by_parent.get("embedding", 0)
        lm_head_b += scale_by_parent.get("lm_head", 0)
        mtp_b += scale_by_parent.get("mtp", 0)
        routed_b += scale_by_parent.get("moe_routed_experts", 0)
        gate_norm_b += scale_by_parent.get("moe_gate_and_norms", 0)
        unclass_b += scale_by_parent.get("vision", 0)
        tp_scale_b = sum(scale_by_parent.get(parent, 0) for parent in (
            "attn_projections", "linear_attn", "ffn_dense", "moe_shared_experts",
        ))

        # Worst-case PP stage accounting (stage 0 has embed; last stage has lm_head + mtp).
        routed_div = ep if ep > 1 else tp
        per_layer_sharded = (
            (attn_b + lin_b + ffn_b + shared_b + tp_scale_b) / tp
            + routed_b / routed_div
            + gate_norm_b
        ) / n_layers

        worst_stage_weight_b = 0.0
        worst_stage_idx = 0
        base_layers_per_stage = n_layers // pp
        rem_layers = n_layers % pp
        for stage_idx in range(pp):
            stage_layers = base_layers_per_stage + (1 if stage_idx < rem_layers else 0)
            stage_b = stage_layers * per_layer_sharded + unclass_b
            if stage_idx == 0:
                stage_b += embed_b / tp
            if stage_idx == pp - 1:
                stage_b += (lm_head_b / tp) + (mtp_b / tp)
            if stage_b >= worst_stage_weight_b:
                worst_stage_weight_b = stage_b
                worst_stage_idx = stage_idx

    weights_gib = worst_stage_weight_b / _GIB

    # KV cache + Hybrid-SSM recurrent state (worst-case PP stage layer count).
    stage_layers_max = math.ceil(n_layers / pp)
    full_ids = arch.get("full_attn_layer_ids") or []
    lin_ids = arch.get("linear_attn_layer_ids") or []
    total_tagged = len(full_ids) + len(lin_ids)
    if total_tagged > 0:
        l_full_stage = stage_layers_max * (len(full_ids) / total_tagged)
        l_lin_stage = stage_layers_max * (len(lin_ids) / total_tagged)
    else:
        l_full_stage = float(stage_layers_max)
        l_lin_stage = 0.0

    batch_per_dp = max(1, math.ceil(max_num_seqs / dp))
    f_page = (block_size / (2.0 * max(1, max_model_len))) + ((1.0 / 128.0) if kv_is_quant else 0.0)

    mla = attn.get("mla")
    kv_head_replicated = False
    if mla is not None:
        latent_dim = mla["kv_lora_rank"] + mla["qk_rope_head_dim"]
        idx_dim = int(mla.get("index_head_dim") or 0)
        kv_bytes_per_token_rank = (
            l_full_stage * (latent_dim * kv_bpe + idx_dim * kv_bpe) * (1.0 + f_page) / cp
        )
    else:
        kv_head_replicated = tp > n_kv
        kv_heads_rank = 1.0 if tp >= n_kv else (n_kv / tp)
        kv_bytes_per_token_rank = (
            l_full_stage * 2.0 * kv_heads_rank * head_dim * kv_bpe * (1.0 + f_page) / cp
        )

    kv_cache_bytes = batch_per_dp * max_model_len * kv_bytes_per_token_rank

    ssm_state_per_seq_bytes = 0.0
    lin_attn = attn.get("linear_attention")
    if lin_attn and "state_bytes_per_request" in lin_attn:
        ssm_state_per_seq_bytes = lin_attn["state_bytes_per_request"] / (tp * pp)
    elif l_lin_stage > 0 and lin_attn is not None:
        lv_heads = max(1.0, float(lin_attn.get("linear_num_value_heads") or 16) / tp)
        dk = int(lin_attn.get("linear_key_head_dim") or head_dim)
        dv = int(lin_attn.get("linear_value_head_dim") or head_dim)
        conv_k = int(lin_attn.get("conv_kernel") or 4)
        inner_rank = lv_heads * dv
        # Recurrent state FP32 (4B) + conv1d window BF16 (2B), strictly constant in max_model_len!
        ssm_state_per_seq_bytes = l_lin_stage * (lv_heads * dk * dv * 4.0 + conv_k * inner_rank * 2.0)

    ssm_state_bytes = batch_per_dp * ssm_state_per_seq_bytes
    kv_total_bytes = kv_cache_bytes + ssm_state_bytes
    kv_cache_gib = kv_total_bytes / _GIB
    ssm_state_gib = ssm_state_bytes / _GIB

    # Peak activations + MoE AllToAll/MC2 dispatch-combine staging buffers.
    act_bpe = 2.0
    if role == "pd_decode":
        t_step = batch_per_dp * (1 + max(0, mtp_tokens))
    else:
        t_step = min(batch_per_dp * max_model_len, max(4096, batch_per_dp * 512))
    act_dense_bytes = (
        t_step * (6.0 * hidden + (2.0 * inter) / tp) * act_bpe
        + batch_per_dp * (vocab / tp) * 4.0
    )
    act_moe_bytes = 0.0
    if moe is not None:
        top_k = moe["num_experts_per_tok"]
        c_imbalance = 2.0 if ep > 1 else 1.0
        act_moe_bytes = t_step * top_k * hidden * act_bpe * c_imbalance
    activations_gib = (act_dense_bytes + act_moe_bytes) / _GIB

    # Runtime reserves: ACLGraph capture + CANN/HCCL/allocator reserve.
    graph_capture_gib = (
        0.0
        if enforce_eager or role == "pd_prefill"
        else round(1.2 + min(2.3, 0.03 * min(batch_per_dp, 64)), 4)
    )
    comm_groups = int(tp > 1) + int(ep > 1) + int(pp > 1) + int(role != "colocated")
    cann_hccl_gib = 1.5 + 0.25 * comm_groups + 0.05 * sku_profile.hbm_capacity_gib
    runtime_overhead_gib = graph_capture_gib + cann_hccl_gib

    total_gib = weights_gib + kv_cache_gib + activations_gib + runtime_overhead_gib
    hbm_cap = sku_profile.hbm_capacity_gib
    hbm_util = total_gib / hbm_cap
    safe_budget_gib = hbm_cap * hbm_safety_ceiling
    headroom_gib = safe_budget_gib - total_gib
    fits_hbm = hbm_util <= hbm_safety_ceiling
    feasible = fits_hbm and representable_tp == tp

    buckets = {
        "weights": weights_gib,
        "kv_cache": kv_cache_gib,
        "activations": activations_gib,
        "runtime_overhead": runtime_overhead_gib,
    }
    overflow_bucket = None if fits_hbm else max(buckets, key=buckets.__getitem__)
    infeasible_reason = None if feasible else "hbm_exceeded" if not fits_hbm else "heads_not_divisible_by_tp"

    # Compute exact max_kv_tokens_per_rank and max_batch_hbm inside safe ceiling.
    per_seq_kv_gib = (max_model_len * kv_bytes_per_token_rank + ssm_state_per_seq_bytes) / _GIB
    per_seq_logit_gib = ((vocab / tp) * 4.0) / _GIB
    fixed_non_kv_gib = weights_gib + runtime_overhead_gib + (act_dense_bytes + act_moe_bytes) / _GIB
    available_for_kv_gib = max(0.0, safe_budget_gib - fixed_non_kv_gib)
    max_kv_tokens_per_rank = (
        int((available_for_kv_gib * _GIB) // kv_bytes_per_token_rank)
        if kv_bytes_per_token_rank > 0
        else 0
    )
    per_seq_total_gib = per_seq_kv_gib + per_seq_logit_gib
    fixed_base_gib = weights_gib + runtime_overhead_gib
    max_batch_hbm = (
        int(max(0.0, safe_budget_gib - fixed_base_gib) // per_seq_total_gib)
        if per_seq_total_gib > 0 and safe_budget_gib > fixed_base_gib
        else 0
    )

    return {
        "feasible": feasible,
        "infeasible_reason": infeasible_reason,
        "overflow_bucket": overflow_bucket,
        "hbm_capacity_gib": round(hbm_cap, 4),
        "hbm_capacity_source": sku_profile.hbm_capacity_source,
        "hbm_safety_ceiling": round(hbm_safety_ceiling, 4),
        "hbm_utilization": round(hbm_util, 4),
        "total_gib": round(total_gib, 4),
        "headroom_gib": round(headroom_gib, 4),
        "weights_gib": round(weights_gib, 4),
        "nz_pad_gib": 0.0,
        "kv_cache_gib": round(kv_cache_gib, 4),
        "ssm_state_gib": round(ssm_state_gib, 4),
        "activations_gib": round(activations_gib, 4),
        "graph_capture_gib": round(graph_capture_gib, 4),
        "cann_hccl_gib": round(cann_hccl_gib, 4),
        "runtime_overhead_gib": round(runtime_overhead_gib, 4),
        "worst_pp_stage": worst_stage_idx,
        "kv_head_replicated": kv_head_replicated,
        "effective_weight_recipe": eff_recipe,
        "weight_projection": weight_projection,
        "kv_dtype": kv_name,
        "batch_per_dp": batch_per_dp,
        "max_batch_hbm": max_batch_hbm,
        "max_kv_tokens_per_rank": max_kv_tokens_per_rank,
    }


def _divisors(n: int) -> list[int]:
    out: list[int] = []
    for k in range(1, int(math.isqrt(n)) + 1):
        if n % k == 0:
            out.append(k)
            if k * k != n:
                out.append(n // k)
    return sorted(out)


def _select_compute_peak_flops(sku_profile: SkuProfile, recipe: str) -> float | None:
    if not sku_profile.calibrated or not sku_profile.compute_peaks:
        return None
    peaks = sku_profile.compute_peaks
    up = recipe.upper()
    candidates: tuple[str, ...]
    if "FP8" in up or "MXFP8" in up:
        candidates = ("fp8_e4m3", "int8", "bf16", "fp16")
    elif "W4" in up or "INT4" in up or "AWQ" in up or "GPTQ" in up or "W8" in up or "INT8" in up:
        candidates = ("int8", "bf16", "fp16")
    elif "FP16" in up:
        candidates = ("fp16", "bf16")
    elif "FP32" in up:
        candidates = ("fp32", "bf16")
    else:
        candidates = ("bf16", "fp16")
    for key in candidates:
        val = peaks.get(key)
        if val is not None and val > 0:
            return float(val)
    return None


def _estimate_analytical_roofline(
    bp: Mapping[str, Any],
    sku_profile: SkuProfile,
    hbm: Mapping[str, Any],
    *,
    tp: int,
    pp: int,
    ep: int,
    dp: int,
    world_size: int,
    ranks_per_node: int,
    max_model_len: int,
    cross_node_tp: bool,
) -> dict[str, Any]:
    """Compute Phase-A analytical roofline lower bounds using calibrated SKU peaks (never fabricated)."""
    peak_flops = _select_compute_peak_flops(sku_profile, str(hbm["effective_weight_recipe"]))
    hbm_bw = sku_profile.hbm_bytes_per_s
    if peak_flops is None or hbm_bw is None or hbm_bw <= 0:
        return {
            "ttft_roofline_ms": None,
            "tpot_roofline_ms": None,
            "comm_overhead_ratio": None,
            "goodput_roofline_tps_per_die": None,
        }

    arch = bp["architecture"]
    n_layers = max(1, int(arch.get("num_hidden_layers") or 1))
    hidden = max(1, int(arch.get("hidden_size") or 4096))
    active_params = max(
        1, int((bp.get("weight_accounting") or {}).get("active_params_per_token") or 1)
    )
    batch_per_dp = max(1, int(hbm["batch_per_dp"]))
    prefill_tokens = min(max_model_len, max(512, int(max_model_len * 0.75)))
    eff_flops_per_tok = 2.0 * active_params + 4.0 * n_layers * hidden * min(prefill_tokens, 8192)

    weights_bytes_rank = float(hbm["weights_gib"]) * _GIB
    kv_bytes_rank = float(hbm["kv_cache_gib"]) * _GIB

    intra_bw = sku_profile.intra_node_bytes_per_s
    inter_bw = sku_profile.inter_node_bytes_per_s
    if intra_bw is None or inter_bw is None:
        from mindie_agent.workflows.model_ceiling import _materialized_workflow_hardware

        hardware = _materialized_workflow_hardware(sku_profile.sku, sku_profile.topology_preset)
        channels = hardware["transfer_channels"]
        intra_bw = channels["d2d_intra_node"]["effective_uni_bw_gbps"] * 1e9
        inter_bw = channels["d2d_inter_node"]["effective_uni_bw_gbps"] * 1e9
    tp_bw = inter_bw if cross_node_tp else intra_bw
    ep_cross_node = ep > ranks_per_node
    ep_bw = inter_bw if ep_cross_node else intra_bw

    # Prefill roofline
    prefill_comp_s = (prefill_tokens * eff_flops_per_tok) / max(1.0, tp * pp * peak_flops)
    prefill_mem_s = weights_bytes_rank / hbm_bw
    tp_allreduce_bytes_prefill = (
        2.0 * n_layers * (2.0 * (tp - 1) / tp) * prefill_tokens * hidden * 2.0 if tp > 1 else 0.0
    )
    ep_comm_bytes_prefill = (
        2.0 * n_layers * prefill_tokens * hidden * 2.0 * ((ep - 1) / ep) if ep > 1 else 0.0
    )
    pp_comm_bytes = 2.0 * (pp - 1) * prefill_tokens * hidden * 2.0 if pp > 1 else 0.0
    prefill_comm_s = (
        tp_allreduce_bytes_prefill / tp_bw
        + ep_comm_bytes_prefill / ep_bw
        + pp_comm_bytes / inter_bw
    )
    ttft_s = max(prefill_comp_s, prefill_mem_s) + prefill_comm_s

    # Decode roofline (one step across batch_per_dp)
    decode_comp_s = (batch_per_dp * 2.0 * active_params) / max(1.0, tp * pp * peak_flops)
    decode_mem_s = (weights_bytes_rank + kv_bytes_rank) / hbm_bw
    tp_allreduce_bytes_dec = (
        2.0 * n_layers * (2.0 * (tp - 1) / tp) * batch_per_dp * hidden * 2.0 if tp > 1 else 0.0
    )
    ep_comm_bytes_dec = (
        2.0 * n_layers * batch_per_dp * hidden * 2.0 * ((ep - 1) / ep) if ep > 1 else 0.0
    )
    decode_comm_s = tp_allreduce_bytes_dec / tp_bw + ep_comm_bytes_dec / ep_bw
    # Add microsecond collective launch floor per layer when TP/EP > 1
    decode_comm_s += n_layers * (12e-6 if tp > 1 else 0.0) + n_layers * (20e-6 if ep > 1 else 0.0)
    tpot_s = max(decode_comp_s, decode_mem_s) + decode_comm_s
    comm_ratio = decode_comm_s / max(1e-9, tpot_s)
    goodput_tps_per_die = (batch_per_dp * dp / max(1e-9, tpot_s)) / max(1, world_size)

    return {
        "ttft_roofline_ms": round(ttft_s * 1000.0, 3),
        "tpot_roofline_ms": round(tpot_s * 1000.0, 3),
        "comm_overhead_ratio": round(comm_ratio, 4),
        "goodput_roofline_tps_per_die": round(goodput_tps_per_die, 2),
    }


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
    if canonical not in catalog["presets"] or key == "c8":
        raise AdvisorUsageError(f"Unsupported Sim weight recipe {recipe!r}", error_code="INVALID_QUANT_RECIPE")
    return canonical


def _map_kv_dtype_for_sim(kv_dtype: str) -> str | None:
    raw = kv_dtype.strip().lower() if isinstance(kv_dtype, str) else ""
    if not raw or raw == "auto":
        return None
    if raw == "c8":
        return "int8"
    if raw == "fp8":
        return "fp8_e4m3"
    if raw == "bfloat16":
        return "bf16"
    if raw == "float16":
        return "fp16"
    return raw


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
    br = solve_out.get("bottleneck_roofline")
    if not isinstance(br, Mapping) or not br:
        return None
    rf = br.get("roofline") if isinstance(br.get("roofline"), Mapping) else {}
    top_raw = br.get("top_families") if isinstance(br.get("top_families"), list) else []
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
        "step_ms": _safe_round_float(br.get("step_ms"), 4),
        "compute_eff": _safe_round_float(rf.get("cube_mfu"), 4),
        "vector_eff": _safe_round_float(rf.get("vec_mfu"), 4),
        "memory_bw_eff": _safe_round_float(rf.get("mbu"), 4),
        "link_util": _safe_round_float(rf.get("link_util"), 4),
        "cv_overlap": _safe_round_float(rf.get("cv_overlap"), 4),
        "roofline_efficiency": _safe_round_float(rf.get("roofline_efficiency"), 4),
        "top_families": top_families,
    }


def _sim_out_has_feasible_winner(sim_out: Mapping[str, Any] | None) -> bool:
    """Return True only when `mindie_sim` reports a feasible causal solution with a concrete winner."""
    if not isinstance(sim_out, Mapping):
        return False
    solve_out = sim_out.get("solve") if isinstance(sim_out.get("solve"), Mapping) else {}
    if solve_out.get("feasible") is False:
        return False
    rec_dep = (
        solve_out.get("recommended_deployment")
        if isinstance(solve_out.get("recommended_deployment"), Mapping)
        else {}
    )
    if rec_dep.get("feasible") is False:
        return False
    best_cfg = (
        rec_dep.get("best_configuration")
        or rec_dep.get("best_colocated")
        or rec_dep.get("best_pd")
    )
    if not isinstance(best_cfg, Mapping):
        return False
    return best_cfg.get("feasible") is not False


def _extract_sim_infeasible_reason(sim_out: Mapping[str, Any] | None) -> str:
    if not isinstance(sim_out, Mapping):
        return "causal_solver_no_feasible_deployment"
    solve_out = sim_out.get("solve") if isinstance(sim_out.get("solve"), Mapping) else {}
    rec_dep = (
        solve_out.get("recommended_deployment")
        if isinstance(solve_out.get("recommended_deployment"), Mapping)
        else {}
    )
    best_cfg = (
        rec_dep.get("best_configuration")
        or rec_dep.get("best_colocated")
        or rec_dep.get("best_pd")
    )
    for container in (solve_out, rec_dep, best_cfg if isinstance(best_cfg, Mapping) else {}):
        for key in ("infeasible_reason", "limiting_constraint", "reason"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    ledger = solve_out.get("capacity_ledger")
    if isinstance(ledger, Mapping) and ledger.get("feasible") is False:
        return "hbm_capacity_exceeded"
    return "causal_solver_no_feasible_deployment"


def _compact_sim_causal_ranking(
    sim_out: Mapping[str, Any],
    *,
    deployment_mode: str,
    solve_mode: str,
    provenance: str,
) -> dict[str, Any]:
    solve_out = sim_out.get("solve") if isinstance(sim_out.get("solve"), Mapping) else {}
    rec_dep = (
        solve_out.get("recommended_deployment")
        if isinstance(solve_out.get("recommended_deployment"), Mapping)
        else {}
    )
    best_cfg = (
        rec_dep.get("best_configuration")
        or rec_dep.get("best_colocated")
        or rec_dep.get("best_pd")
    )
    best_metrics = _extract_sim_causal_metrics(best_cfg if isinstance(best_cfg, Mapping) else None)
    causal_feasible = _sim_out_has_feasible_winner(sim_out) and best_metrics is not None
    effective_best = best_metrics if causal_feasible else None
    runner_ups = [
        m
        for row in (rec_dep.get("runner_ups") or ())[:3]
        if isinstance(row, Mapping) and (m := _extract_sim_causal_metrics(row)) is not None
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
        "infeasible_reason": None if causal_feasible else _extract_sim_infeasible_reason(sim_out),
        "winner_mode": rec_dep.get("winner_mode") or solve_out.get("deployment_mode") or deployment_mode,
        "provenance": provenance,
        "dev_zero_ctx_verified": sim_out.get("dev_zero_ctx_verified") is True,
        "stack_representable_only": sim_out.get("stack_representable_only") is True,
        "predicted": effective_best,
        "best_configuration": effective_best,
        "efficiency_4d": _extract_sim_efficiency_4d(solve_out),
        "capacity_ledger": ledger_compact,
        "runner_ups": runner_ups if causal_feasible else [],
    }


def _merge_sim_winner_into_strategies(
    feasible_list: list[dict[str, Any]],
    *,
    bp: Mapping[str, Any],
    sku_profile: SkuProfile,
    sim_out: Mapping[str, Any],
    world_size: int,
    ranks_per_node: int,
    num_nodes: int,
    max_model_len: int,
    max_num_seqs: int,
    dtype: str,
    quant: str,
    kv_dtype: str,
    norm_stack: str,
    hbm_safety_ceiling: float,
    deployment_mode: str,
) -> list[dict[str, Any]]:
    """Promote the `mindie_sim` causal winner to rank 1 and attach causal metrics to matched strategies."""
    solve_out = sim_out.get("solve") if isinstance(sim_out.get("solve"), Mapping) else {}
    rec_dep = (
        solve_out.get("recommended_deployment")
        if isinstance(solve_out.get("recommended_deployment"), Mapping)
        else {}
    )
    best_cfg = (
        rec_dep.get("best_configuration")
        or rec_dep.get("best_colocated")
        or rec_dep.get("best_pd")
    )

    by_tuple: dict[tuple[int, int, int, int], dict[str, Any]] = {
        (int(item["tp"]), int(item["pp"]), int(item["ep"]), int(item["dp"])): item
        for item in feasible_list
    }
    for row in rec_dep.get("runner_ups") or ():
        if not isinstance(row, Mapping):
            continue
        tup = _extract_parallel_tuple(row)
        if tup is not None and tup in by_tuple:
            by_tuple[tup]["sim_causal"] = _extract_sim_causal_metrics(row)

    winner_entry: dict[str, Any] | None = None
    if isinstance(best_cfg, Mapping):
        best_metrics = _extract_sim_causal_metrics(best_cfg)
        win_tup = _extract_parallel_tuple(best_cfg)
        if win_tup is not None and win_tup in by_tuple:
            winner_entry = by_tuple[win_tup]
            winner_entry["sim_causal"] = best_metrics
        elif win_tup is not None:
            tp, pp, ep, dp = win_tup
            node_domain = sku_profile.physical_ranks_per_node or ranks_per_node
            cross_node_tp = (num_nodes > 1 and tp > ranks_per_node) or (tp > node_domain)
            vllm_ep_ok = ep == 1 or ep == dp * tp
            a3_aligned = sku_profile.architecture != "A3" or is_a3_tp_width(tp)
            hbm_role = deployment_mode if deployment_mode in ("pd_prefill", "pd_decode") else "colocated"
            hbm = compute_hbm_budget(
                bp,
                sku_profile,
                tp=tp,
                pp=pp,
                ep=ep,
                dp=dp,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                dtype=dtype,
                quant=quant,
                kv_dtype=kv_dtype,
                hbm_safety_ceiling=hbm_safety_ceiling,
                role=hbm_role,
            )
            roofline = _estimate_analytical_roofline(
                bp,
                sku_profile,
                hbm,
                tp=tp,
                pp=pp,
                ep=ep,
                dp=dp,
                world_size=world_size,
                ranks_per_node=ranks_per_node,
                max_model_len=max_model_len,
                cross_node_tp=cross_node_tp,
            )
            winner_entry = {
                "strategy_id": f"tp{tp}_pp{pp}_ep{ep}_dp{dp}",
                "tp": tp,
                "pp": pp,
                "ep": ep,
                "dp": dp,
                "world_size": world_size,
                "cross_node_tp": cross_node_tp,
                "vllm_ascend_ep_supported": vllm_ep_ok,
                "stack_compatible": vllm_ep_ok if norm_stack == "vllm-ascend" else True,
                "a3_dual_die_aligned": a3_aligned,
                "hbm": hbm,
                "roofline": roofline,
                "sim_causal": best_metrics,
                "warnings": [],
            }

    if not _sim_out_has_feasible_winner(sim_out):
        return []

    if winner_entry is not None:
        ordered = [winner_entry] + [item for item in feasible_list if item is not winner_entry]
    else:
        return []
    for rank_idx, item in enumerate(ordered, start=1):
        item["rank"] = rank_idx
    return ordered


def _parallel_die_count(par: Mapping[str, Any] | None) -> int | None:
    if not isinstance(par, Mapping):
        return None
    tp = max(1, int(par.get("tp") or 1))
    dp = max(1, int(par.get("dp") or 1))
    pp = max(1, int(par.get("pp") or 1))
    return tp * dp * pp


def _parse_p_to_d_ratio(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, str) or ":" not in raw:
        return None
    parts = raw.split(":", 1)
    try:
        p_w = max(1, int(parts[0].strip()))
        d_w = max(1, int(parts[1].strip()))
    except ValueError:
        return None
    return p_w, d_w


def _compute_pd_placement(
    best_cfg: Mapping[str, Any] | None,
    *,
    num_cards: int,
    num_nodes: int,
    model_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Compute disjoint Prefill/Decode device & node pools plus non-colliding ports for PD launch scripts."""
    cards = max(1, int(num_cards))
    nodes = max(1, int(num_nodes))
    world_size = cards * nodes
    cfg = best_cfg if isinstance(best_cfg, Mapping) else {}
    p_par = cfg.get("prefill_parallel") if isinstance(cfg.get("prefill_parallel"), Mapping) else None
    d_par = cfg.get("decode_parallel") if isinstance(cfg.get("decode_parallel"), Mapping) else None
    p_dies = _parallel_die_count(p_par)
    d_dies = _parallel_die_count(d_par)
    warnings: list[str] = []

    if p_dies is None or d_dies is None:
        ratio = _parse_p_to_d_ratio(cfg.get("p_to_d_ratio"))
        if ratio is not None:
            p_w, d_w = ratio
            if world_size >= 2:
                p_dies = max(1, min(world_size - 1, round(world_size * p_w / (p_w + d_w))))
                d_dies = max(1, world_size - p_dies)
            else:
                p_dies, d_dies = 1, 1
        elif world_size >= 2:
            p_dies = world_size // 2
            d_dies = world_size - p_dies
        else:
            p_dies, d_dies = 1, 1

    if nodes == 1:
        if cards >= 2:
            if p_dies + d_dies <= cards:
                p_count, d_count = p_dies, d_dies
            else:
                p_count = max(1, min(cards - 1, round(cards * p_dies / max(1, p_dies + d_dies))))
                d_count = cards - p_count
            p_devs = list(range(0, p_count))
            d_devs = list(range(p_count, p_count + d_count))
        else:
            p_devs = [0]
            d_devs = [0]
            warnings.append("pd_single_card_cannot_partition_devices: num_cards=1 shares device 0 across PD roles")
        p_nodes = [0]
        d_nodes = [0]
    else:
        p_node_cnt = max(1, math.ceil(p_dies / cards))
        d_node_cnt = max(1, math.ceil(d_dies / cards))
        if p_dies + d_dies <= cards:
            p_nodes = [0]
            d_nodes = [1]
            p_devs = list(range(0, p_dies))
            d_devs = list(range(p_dies, p_dies + d_dies))
        elif p_node_cnt + d_node_cnt <= nodes:
            p_nodes = list(range(0, p_node_cnt))
            d_nodes = list(range(p_node_cnt, p_node_cnt + d_node_cnt))
            p_devs = list(range(0, min(cards, p_dies)))
            d_devs = list(range(0, min(cards, d_dies)))
        else:
            eff_p = min(max(1, p_dies), max(1, world_size - 1))
            eff_d = max(1, min(d_dies, world_size - eff_p))
            p_global = list(range(0, eff_p))
            d_global = list(range(eff_p, eff_p + eff_d))
            p_nodes = sorted({g // cards for g in p_global})
            d_nodes = sorted({g // cards for g in d_global})
            # Local device indices on the lead node of each pool stay disjoint on any shared boundary node.
            p_devs = sorted({g % cards for g in p_global if g // cards == p_nodes[0]})
            d_devs = sorted({g % cards for g in d_global if g // cards == d_nodes[0]})

    p_vis = ",".join(str(i) for i in p_devs)
    d_vis = ",".join(str(i) for i in d_devs)
    placement: dict[str, Any] = {
        "prefill": {
            "role": "prefill",
            "node_ids": p_nodes,
            "nnodes": len(p_nodes),
            "ranks_per_node": len(p_devs),
            "visible_devices": p_vis,
            "device_ids": p_devs,
            "port": _PD_PREFILL_PORT,
            "data_parallel_rpc_port": _PD_PREFILL_DP_RPC_PORT,
            "hccl_base_port": _PD_PREFILL_HCCL_BASE_PORT,
            "kv_port": _PD_PREFILL_KV_PORT,
        },
        "decode": {
            "role": "decode",
            "node_ids": d_nodes,
            "nnodes": len(d_nodes),
            "ranks_per_node": len(d_devs),
            "visible_devices": d_vis,
            "device_ids": d_devs,
            "port": _PD_DECODE_PORT,
            "data_parallel_rpc_port": _PD_DECODE_DP_RPC_PORT,
            "hccl_base_port": _PD_DECODE_HCCL_BASE_PORT,
            "kv_port": _PD_DECODE_KV_PORT,
        },
    }
    runtime_binding: dict[str, Any] = {
        "prefill": {
            "ascend_rt_visible_devices": p_vis,
            "visible_devices": p_vis,
            "port": _PD_PREFILL_PORT,
            "nnodes": len(p_nodes),
            "node_rank": 0,
            "ranks_per_node": len(p_devs),
            "data_parallel_rpc_port": _PD_PREFILL_DP_RPC_PORT,
        },
        "decode": {
            "ascend_rt_visible_devices": d_vis,
            "visible_devices": d_vis,
            "port": _PD_DECODE_PORT,
            "nnodes": len(d_nodes),
            "node_rank": 0,
            "ranks_per_node": len(d_devs),
            "data_parallel_rpc_port": _PD_DECODE_DP_RPC_PORT,
        },
    }
    if model_path:
        runtime_binding["model_path"] = str(model_path)
    return placement, runtime_binding, warnings


_KV_XFER_FLAG_RE = re.compile(r"(--kv-transfer-config\s+')([^']+)(')")
_DP_SIZE_FLAG_RE = re.compile(r"--data-parallel-size\s+(\d+)")
_VISIBLE_DEV_LINE_RE = re.compile(r'^export ASCEND_RT_VISIBLE_DEVICES=.*$', re.MULTILINE)


def _inject_pd_role_ports_and_comments(
    script: str,
    *,
    role: str,
    role_info: Mapping[str, Any],
) -> str:
    """Ensure a PD role script carries disjoint devices, non-colliding ports, and pool placement comments."""
    vis = str(role_info["visible_devices"])
    port = int(role_info["port"])
    dp_rpc_port = int(role_info["data_parallel_rpc_port"])
    hccl_port = int(role_info["hccl_base_port"])
    kv_port = int(role_info["kv_port"])
    node_ids = list(role_info.get("node_ids") or [0])

    out = script
    # Enforce exact disjoint ASCEND_RT_VISIBLE_DEVICES for this role.
    if _VISIBLE_DEV_LINE_RE.search(out):
        out = _VISIBLE_DEV_LINE_RE.sub(f'export ASCEND_RT_VISIBLE_DEVICES="{vis}"', out, count=1)

    # Inject distinct kv_port into --kv-transfer-config JSON so producer/consumer never collide.
    def _patch_kv_json(match: re.Match[str]) -> str:
        prefix, raw_json, suffix = match.group(1), match.group(2), match.group(3)
        try:
            obj = json.loads(raw_json)
        except ValueError:
            return match.group(0)
        if isinstance(obj, dict):
            obj["kv_port"] = kv_port
            return f"{prefix}{json.dumps(obj, separators=(',', ':'), sort_keys=True)}{suffix}"
        return match.group(0)

    out = _KV_XFER_FLAG_RE.sub(_patch_kv_json, out, count=1)

    # Ensure --port and (when DP > 1) --data-parallel-rpc-port are explicitly non-colliding.
    extra_cli: list[str] = []
    if f"--port {port}" not in out and "--port " not in out:
        extra_cli.append(f"  --port {port}")
    dp_match = _DP_SIZE_FLAG_RE.search(out)
    dp_size = int(dp_match.group(1)) if dp_match else 1
    if (dp_size > 1 or int(role_info.get("nnodes") or 1) > 1) and "--data-parallel-rpc-port" not in out:
        extra_cli.append(f"  --data-parallel-rpc-port {dp_rpc_port}")
    if extra_cli:
        stripped = out.rstrip()
        if stripped.endswith("\\"):
            out = stripped + "\n" + " \\\n".join(extra_cli) + "\n"
        else:
            out = stripped + " \\\n" + " \\\n".join(extra_cli) + "\n"

    # Insert PD pool placement comment & distinct HCCL base port right after `set -euo pipefail`.
    env_inject: list[str] = [
        (
            f"# PD Pool ({role}): nodes={node_ids} | visible_devices={vis} | "
            f"port={port} | dp_rpc_port={dp_rpc_port} | hccl_base_port={hccl_port} | kv_port={kv_port}"
        ),
    ]
    if "HCCL_IF_BASE_PORT=" not in out:
        env_inject.append(f"export HCCL_IF_BASE_PORT={hccl_port}")
    if "ASCEND_RT_VISIBLE_DEVICES=" not in out:
        env_inject.append(f'export ASCEND_RT_VISIBLE_DEVICES="{vis}"')
    marker = "set -euo pipefail\n"
    block = "\n".join(env_inject) + "\n"
    return out.replace(marker, marker + block, 1) if marker in out else block + out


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

    def __init__(self, message: str, *, error_code: str, remediation: str | None = None) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                remediation
                if remediation is not None
                else (
                    "Pass `--analytical-only` for fast analytical HBM & roofline sizing, "
                    "offload to a remote Linux/Ascend server via `--target <alias>`, "
                    "or increase `MINDIE_WORKFLOW_SIM_TIMEOUT_S`."
                )
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
        )


def _resolve_sim_worker_timeout_s(explicit: float | None = None) -> float:
    if explicit is not None and math.isfinite(float(explicit)) and float(explicit) > 0:
        return float(explicit)
    raw_env = os.environ.get("MINDIE_WORKFLOW_SIM_TIMEOUT_S", "").strip()
    if raw_env:
        try:
            parsed = float(raw_env)
            if math.isfinite(parsed) and parsed > 0:
                return parsed
        except ValueError:
            pass
    return _DEFAULT_SIM_WORKER_TIMEOUT_S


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
                env_overrides=_build_child_pythonpath_env(),
                max_capture_bytes=4 * 1024 * 1024,
            )
        )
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
    stack: str = "vllm-ascend",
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
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Enumerate valid TP/PP/EP/DP topologies, filter HBM <= 0.90, and rank."""
    bp = _blueprint_dict(blueprint)
    arch = _validated_blueprint_architecture(bp)
    attn = arch["attention"]
    moe = arch.get("moe")
    norm_stack = _normalize_stack_name(stack)
    norm_dep_mode = _normalize_deployment_mode(deployment_mode)
    eff_use_sim = _validate_use_sim(use_sim)
    norm_solve_mode = _normalize_sim_solve_mode(sim_solve_mode)
    eff_prompt_opt = _validate_optional_positive_int(prompt_tokens, "prompt_tokens")
    eff_output_opt = _validate_optional_positive_int(output_tokens, "output_tokens")
    eff_ttft_opt = _validate_optional_positive_float(ttft_slo_ms, "ttft_slo_ms")
    eff_tpot_opt = _validate_optional_positive_float(tpot_slo_ms, "tpot_slo_ms")
    eff_timeout_s = _resolve_sim_worker_timeout_s(sim_timeout_s)

    cal_overlay = _validate_and_load_calibration_bundle(
        calibration_bundle,
        sku_profile=sku_profile,
        allow_cross_sku_overlay=allow_cross_sku_overlay,
        auto_discovered=auto_discovered_calibration,
    )

    world_size = num_cards * num_nodes
    ranks_per_node = num_cards
    n_heads = max(1, int(attn.get("num_attention_heads") or 1))
    n_layers = max(1, int(arch.get("num_hidden_layers") or 1))
    head_dim = max(1, int(attn.get("head_dim") or 128))
    node_domain = sku_profile.physical_ranks_per_node or ranks_per_node
    hbm_role = norm_dep_mode if norm_dep_mode in ("pd_prefill", "pd_decode") else "colocated"

    tp_candidates = [d for d in _divisors(world_size) if d == 1 or n_heads % d == 0]
    if not tp_candidates:
        tp_candidates = [1]

    n_routed = int(moe.get("n_routed_experts") or 0) if moe is not None else 0
    feasible_list: list[dict[str, Any]] = []
    infeasible_list: list[dict[str, Any]] = []

    for tp in tp_candidates:
        rem = world_size // tp
        for pp in _divisors(rem):
            if pp > n_layers:
                continue
            dp = rem // pp
            ep_pool: list[int] = [1]
            if moe is not None and n_routed > 1:
                dp_tp = dp * tp
                for ep_cand in _divisors(dp_tp):
                    if ep_cand > 1 and n_routed % ep_cand == 0:
                        ep_pool.append(ep_cand)

            for ep in sorted(set(ep_pool)):
                cross_node_tp = (num_nodes > 1 and tp > ranks_per_node) or (tp > node_domain)
                vllm_ep_ok = ep == 1 or ep == dp * tp
                a3_aligned = sku_profile.architecture != "A3" or is_a3_tp_width(tp)

                hbm = compute_hbm_budget(
                    bp,
                    sku_profile,
                    tp=tp,
                    pp=pp,
                    ep=ep,
                    dp=dp,
                    max_model_len=max_model_len,
                    max_num_seqs=max_num_seqs,
                    dtype=dtype,
                    quant=quant,
                    kv_dtype=kv_dtype,
                    hbm_safety_ceiling=hbm_safety_ceiling,
                    role=hbm_role,
                )
                roofline = _estimate_analytical_roofline(
                    bp,
                    sku_profile,
                    hbm,
                    tp=tp,
                    pp=pp,
                    ep=ep,
                    dp=dp,
                    world_size=world_size,
                    ranks_per_node=ranks_per_node,
                    max_model_len=max_model_len,
                    cross_node_tp=cross_node_tp,
                )

                affinity_warnings: list[str] = []
                if cross_node_tp:
                    affinity_warnings.append("cross_node_tp_warning: TP spans inter-node interconnect")
                if hbm["kv_head_replicated"]:
                    affinity_warnings.append("kv_head_replicated: TP exceeds num_key_value_heads")
                if not vllm_ep_ok:
                    affinity_warnings.append(
                        "unsupported_in_vllm_ascend_cli: vllm-ascend requires EP in {1, DP*TP}"
                    )
                if not a3_aligned:
                    affinity_warnings.append("a3_odd_tp_warning: A3 dual-die favors even TP")
                if (head_dim * 2) % 32 != 0:
                    affinity_warnings.append("ascend_ub_32b_unaligned: head_dim*2 not 32B-aligned")

                stack_compatible = vllm_ep_ok if norm_stack == "vllm-ascend" else True
                entry = {
                    "strategy_id": f"tp{tp}_pp{pp}_ep{ep}_dp{dp}",
                    "tp": tp,
                    "pp": pp,
                    "ep": ep,
                    "dp": dp,
                    "world_size": world_size,
                    "cross_node_tp": cross_node_tp,
                    "vllm_ascend_ep_supported": vllm_ep_ok,
                    "stack_compatible": stack_compatible,
                    "a3_dual_die_aligned": a3_aligned,
                    "hbm": hbm,
                    "roofline": roofline,
                    "warnings": affinity_warnings,
                }
                if hbm["feasible"]:
                    feasible_list.append(entry)
                else:
                    infeasible_list.append(entry)

    def _sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        goodput = item["roofline"]["goodput_roofline_tps_per_die"]
        return (
            0 if not item["cross_node_tp"] else 1,
            0 if item["stack_compatible"] else 1,
            0 if not item["hbm"]["kv_head_replicated"] else 1,
            0 if item["a3_dual_die_aligned"] else 1,
            -(float(goodput) if goodput is not None else 0.0),
            -float(item["hbm"]["headroom_gib"]),
            item["pp"],
            item["tp"],
            -item["ep"],
            item["dp"],
        )

    feasible_list.sort(key=_sort_key)
    for rank_idx, item in enumerate(feasible_list, start=1):
        item["rank"] = rank_idx

    infeasible_list.sort(key=lambda item: (item["hbm"]["hbm_utilization"], item["strategy_id"]))

    phase_a_result: dict[str, Any] = {
        "engine_tier": _ENGINE_TIER_PHASE_A,
        "provenance": _PROVENANCE_PHASE_A,
        "deployment_mode": norm_dep_mode,
        "feasible": bool(feasible_list),
        "infeasible_reason": None if feasible_list else "no_hbm_feasible_strategy",
        "dev_zero_ctx_verified": True,
        "confidence_note": (
            "Analytical HBM & roofline lower bound; run with causal simulation enabled "
            "for operator/graph latency & 4D efficiency."
        ),
        "world_size": world_size,
        "num_cards": num_cards,
        "num_nodes": num_nodes,
        "ranks_per_node": ranks_per_node,
        "evaluated_count": len(feasible_list) + len(infeasible_list),
        "feasible_count": len(feasible_list),
        "infeasible_count": len(infeasible_list),
        "recommended": feasible_list[0] if feasible_list else None,
        "feasible_strategies": feasible_list,
        "infeasible_sample": infeasible_list[:8],
        "calibration_overlay": cal_overlay,
        "sim_causal_ranking": None,
        "sim_launch_config": None,
        "sim_fallback_reason": None,
        "warnings": list(cal_overlay.get("warnings") or ()),
    }

    if eff_use_sim is False:
        return phase_a_result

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
            remediation="Verify installation with `mindie doctor` or pass `--analytical-only` for fast analytical ranking.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )

    if not sku_profile.calibrated:
        raise AdvisorUsageError(
            f"Custom uncalibrated SKU {sku_profile.sku!r} cannot run causal simulation.",
            error_code="SIM_SKU_UNSUPPORTED",
            remediation="Pass a canonical Ascend SKU or `--analytical-only` for analytical HBM sizing.",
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
        "ranks_per_node": ranks_per_node,
        "prompt_tokens": eff_prompt,
        "output_tokens": eff_output,
        "tpot_slo_ms": eff_tpot_slo,
        "ttft_slo_ms": eff_ttft_slo,
        "mode": norm_solve_mode,
        "granted_workers": eff_granted_workers,
    }
    if sku_profile.topology_preset is not None:
        sim_kwargs["topology_preset"] = sku_profile.topology_preset
    sim_quant = _map_quant_for_sim(bp, dtype, quant)
    if sim_quant is None and (bp.get("quantization") or {}).get("source_evidence") == "modelslim_description":
        sim_quant = (bp["sim_config_projection"].get("catalog_model") or {}).get("quant")
    if sim_quant is not None:
        sim_kwargs["quant"] = sim_quant
    resolved_kv, _, _ = _resolve_kv_bytes(kv_dtype, bp["quantization"]["kv_dtype"])
    if sim_quant is not None or kv_dtype.strip().lower() not in {"", "auto"}:
        sim_kwargs["kv_cache_dtype"] = _map_kv_dtype_for_sim(resolved_kv)

    top_phase_a = feasible_list[0] if feasible_list else None
    if norm_dep_mode != "pd_disaggregated" and top_phase_a is not None:
        # Prefer the highest-ranked stack-compatible PP=1 strategy when HBM-feasible to avoid
        # unnecessary pipeline bubbles and enable homogeneous rank-0 graph reuse in mindie_sim.
        pp1_candidates = [
            item
            for item in feasible_list
            if int(item["pp"]) == 1 and bool(item["stack_compatible"])
        ]
        seed = pp1_candidates[0] if pp1_candidates else top_phase_a
        sim_kwargs["pinned_parallel"] = {
            "tp": int(seed["tp"]),
            "dp": int(seed["dp"]),
            "ep": int(seed["ep"]),
            "pp": int(seed["pp"]),
        }
        sim_kwargs["max_sequences_per_dp"] = max(1, int(seed["hbm"]["batch_per_dp"]))
    else:
        sim_kwargs["max_sequences_per_dp"] = max(1, int(max_num_seqs))

    if norm_dep_mode == "pd_disaggregated":
        _, runtime_binding, _ = _compute_pd_placement(
            None,
            num_cards=ranks_per_node,
            num_nodes=num_nodes,
            model_path=model_path,
        )
    else:
        visible_devices = ",".join(str(i) for i in range(max(1, ranks_per_node)))
        runtime_binding = {"ascend_rt_visible_devices": visible_devices}
        if model_path:
            runtime_binding["model_path"] = str(model_path)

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

    def _invoke_sim_rank(call_kw: Mapping[str, Any]) -> dict[str, Any]:
        req_payload = {
            "blueprint": dict(bp),
            "sku": sku_profile.sku,
            "deployment_mode": norm_dep_mode,
            "stack": norm_stack,
            "calibration_bundle": serialized_cal_bundle,
            "calibration_bundle_stage": staged_cal_bundle,
            "allow_cross_sku_overlay": allow_cross_sku_overlay,
            "stack_representable_only": (norm_stack == "vllm-ascend"),
            "render_launch": True,
            "runtime_binding": runtime_binding,
            "sim_kwargs": dict(call_kw),
        }
        if is_remote_offload:
            return _invoke_sim_rank_remote(
                req_payload,
                target_sku=sku_profile.sku,
                offload_decision=offload_decision,
                offload_policy=offload_policy,
                offload_remote_runner=offload_remote_runner,
                timeout_s=eff_timeout_s,
            )
        return _invoke_sim_rank_isolated(
            req_payload,
            target_sku=sku_profile.sku,
            timeout_s=eff_timeout_s,
        )

    def require_sim_attestations(result: Mapping[str, Any]) -> None:
        stack_attestation = result.get("stack_representable_only")
        if (result.get("dev_zero_ctx_verified") is not True or type(stack_attestation) is not bool
                or (norm_stack == "vllm-ascend" and stack_attestation is not True)):
            raise AdvisorUsageError(
                "Causal result lacks required CPU or stack attestations", error_code="SIM_ATTESTATION_MISSING",
            )
        solve = result.get("solve")
        if not isinstance(solve, Mapping) or type(solve.get("feasible")) is not bool:
            raise AdvisorUsageError("Causal result lacks a solve verdict", error_code="SIM_RANKING_INVALID")
        if solve["feasible"] and not _sim_out_has_feasible_winner(result):
            raise AdvisorUsageError("Feasible causal result lacks a winner", error_code="SIM_RANKING_INVALID")

    sim_out = _invoke_sim_rank(sim_kwargs)
    require_sim_attestations(sim_out)
    if "pinned_parallel" in sim_kwargs and not _sim_out_has_feasible_winner(sim_out):
        unpinned_kwargs = {k: v for k, v in sim_kwargs.items() if k != "pinned_parallel"}
        unpinned_kwargs["max_sequences_per_dp"] = max(1, int(max_num_seqs))
        unpinned_out = _invoke_sim_rank(unpinned_kwargs)
        require_sim_attestations(unpinned_out)
        if _sim_out_has_feasible_winner(unpinned_out):
            sim_out = unpinned_out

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

    ranked_feasible = _merge_sim_winner_into_strategies(
        feasible_list,
        bp=bp,
        sku_profile=sku_profile,
        sim_out=sim_out,
        world_size=world_size,
        ranks_per_node=ranks_per_node,
        num_nodes=num_nodes,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        dtype=dtype,
        quant=quant,
        kv_dtype=kv_dtype,
        norm_stack=norm_stack,
        hbm_safety_ceiling=hbm_safety_ceiling,
        deployment_mode=norm_dep_mode,
    )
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
    sim_feasible = bool(sim_causal.get("feasible")) and bool(ranked_feasible)
    if not sim_feasible:
        infeas_reason = str(
            sim_causal.get("infeasible_reason") or _extract_sim_infeasible_reason(sim_out)
        )
        infeas_warnings = _dedupe_strings(
            sim_warnings,
            [
                f"phase_b_sim_infeasible:{infeas_reason}: causal solver found no feasible deployment; "
                "launch sheet generation skipped."
            ],
        )
        infeas_note = (
            f"Causal mindie_sim solver reported no feasible deployment ({infeas_reason}, "
            f"provenance={sim_provenance}, mode={norm_solve_mode}, deployment_mode={norm_dep_mode}); "
            "launch generation skipped."
        )
        return {
            "engine_tier": _ENGINE_TIER_PHASE_B_INFEASIBLE,
            "provenance": sim_provenance,
            "deployment_mode": norm_dep_mode,
            "feasible": False,
            "infeasible_reason": infeas_reason,
            "dev_zero_ctx_verified": True,
            "confidence_note": infeas_note,
            "world_size": world_size,
            "num_cards": num_cards,
            "num_nodes": num_nodes,
            "ranks_per_node": ranks_per_node,
            "evaluated_count": len(feasible_list) + len(infeasible_list),
            "feasible_count": 0,
            "infeasible_count": len(feasible_list) + len(infeasible_list),
            "recommended": None,
            "feasible_strategies": [],
            "infeasible_sample": infeasible_list[:8],
            "calibration_overlay": merged_cal_overlay,
            "sim_causal_ranking": sim_causal,
            "sim_launch_config": None,
            "sim_fallback_reason": None,
            "effective_sim_workers": eff_granted_workers,
            "warnings": infeas_warnings,
        }

    confidence_note = (
        f"Causal mindie_sim ranking (provenance={sim_provenance}, mode={norm_solve_mode}, "
        f"deployment_mode={norm_dep_mode}); CPU-only zero-device-context verified."
    )
    return {
        "engine_tier": _ENGINE_TIER_PHASE_B,
        "provenance": sim_provenance,
        "deployment_mode": norm_dep_mode,
        "feasible": True,
        "infeasible_reason": None,
        "dev_zero_ctx_verified": True,
        "confidence_note": confidence_note,
        "world_size": world_size,
        "num_cards": num_cards,
        "num_nodes": num_nodes,
        "ranks_per_node": ranks_per_node,
        "evaluated_count": len(ranked_feasible) + len(infeasible_list),
        "feasible_count": len(ranked_feasible),
        "infeasible_count": len(infeasible_list),
        "recommended": ranked_feasible[0],
        "feasible_strategies": ranked_feasible,
        "infeasible_sample": infeasible_list[:8],
        "calibration_overlay": merged_cal_overlay,
        "sim_causal_ranking": sim_causal,
        "sim_launch_config": (
            dict(sim_out["launch_config"])
            if isinstance(sim_out.get("launch_config"), Mapping)
            else None
        ),
        "sim_fallback_reason": None,
        "effective_sim_workers": eff_granted_workers,
        "warnings": sim_warnings,
    }


def _quant_flag_for_vllm(recipe: str) -> str | None:
    up = recipe.upper()
    if up in ("BF16", "FP16", "FP32"):
        return None
    if "W8A8" in up or "W4A8" in up or "INT8" in up or "INT4" in up:
        return "ascend"
    if "FP8" in up:
        return "fp8"
    if "AWQ" in up:
        return "awq"
    if "GPTQ" in up:
        return "gptq"
    return None


def _render_banner(
    *,
    framework: str,
    version_pin: str,
    provenance: str,
    blueprint_sha256: str,
    sku: str,
    world_size: int,
    verify_flags: tuple[str, ...],
    target_host: str | None = None,
) -> str:
    lines = [
        "#!/usr/bin/env bash",
        f"# Generated by mindie workflow model-advisor (provenance={provenance}, blueprint_sha256={blueprint_sha256})",
        f"# Target framework: {framework} ({version_pin}) | Target SKU: {sku} x {world_size}",
    ]
    if target_host:
        lines.append(f"# Target host: {target_host}")
    lines.extend(
        [
            f"# IMPORTANT: Verify version-sensitive flags ({', '.join(verify_flags)}) against `{framework} --help` on your target image before production rollout.",
            "set -euo pipefail",
        ]
    )
    return "\n".join(lines)


_CODEC_PLACEHOLDER_MODEL_RE = re.compile(r'vllm serve "/weights/[^"]+"')


def _wrap_codec_vllm_script(
    banner: str,
    raw_script: str,
    *,
    model_path: str | None = None,
) -> str:
    """Wrap a `mindie_sim` codec-rendered vllm-ascend script with our version-annotated advisor banner."""
    body_lines: list[str] = []
    for line in raw_script.splitlines():
        stripped = line.strip()
        if stripped in ("#!/usr/bin/env bash", "set -euo pipefail"):
            continue
        body_lines.append(line)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    parts = [banner]
    if not any("VLLM_USE_V1" in ln for ln in body_lines):
        parts.append("export VLLM_USE_V1=1")
    if body_lines:
        body_text = "\n".join(body_lines)
        if model_path:
            safe_model = model_path.replace('"', '\\"')
            body_text = _CODEC_PLACEHOLDER_MODEL_RE.sub(
                lambda _: f'vllm serve "{safe_model}"',
                body_text,
            )
        parts.append(body_text)
    return "\n".join(parts).rstrip() + "\n"


def render_launch_sheets(
    blueprint: ModelBlueprint | Mapping[str, Any],
    sku_profile: SkuProfile,
    strategy: Mapping[str, Any],
    *,
    model_path: str,
    max_model_len: int,
    max_num_seqs: int,
    num_nodes: int = 1,
    provenance: str = _PROVENANCE_PHASE_A,
    deployment_mode: str = "colocated",
    sim_launch_config: Mapping[str, Any] | None = None,
    pd_placement: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """[Cohesive-Pipeline] Render version-annotated executable launch sheets for vllm-ascend, MindIE-LLM, and SGLang."""
    bp = _blueprint_dict(blueprint)
    model_path, target_host = _normalize_launch_model_path(model_path, bp)
    arch = bp["architecture"]
    attn = arch["attention"]
    moe = arch.get("moe")
    has_mla = attn.get("mla") is not None
    has_moe = moe is not None
    bp_sha = str(bp.get("blueprint_sha256") or "")
    norm_dep_mode = _normalize_deployment_mode(deployment_mode)

    tp = int(strategy["tp"])
    pp = int(strategy["pp"])
    ep = int(strategy["ep"])
    dp = int(strategy["dp"])
    world_size = int(strategy["world_size"])
    ranks_per_node = min(world_size, max(1, world_size // max(1, num_nodes)))
    hbm = strategy["hbm"]
    batch_per_dp = int(hbm["batch_per_dp"])
    eff_recipe = str(hbm["effective_weight_recipe"])
    kv_dtype = str(hbm["kv_dtype"])
    t_chunk = min(max_model_len, max(4096, batch_per_dp * 512))
    visible_devices = ",".join(str(i) for i in range(ranks_per_node))
    quoted_model = shlex.quote(model_path)

    resolved_pd_placement: dict[str, Any] | None = None
    if norm_dep_mode == "pd_disaggregated":
        if isinstance(pd_placement, Mapping) and "prefill" in pd_placement and "decode" in pd_placement:
            resolved_pd_placement = {
                "prefill": dict(pd_placement["prefill"]),
                "decode": dict(pd_placement["decode"]),
            }
        else:
            sim_c = strategy.get("sim_causal") if isinstance(strategy.get("sim_causal"), Mapping) else None
            resolved_pd_placement, _, _ = _compute_pd_placement(
                sim_c,
                num_cards=ranks_per_node,
                num_nodes=num_nodes,
                model_path=model_path,
            )

    # 1. vllm-ascend launch sheet (uses causal sim launch_codec when verified, else analytical renderer)
    vllm_verify = ("--additional-config", "--compilation-config", "--kv-cache-dtype")
    vllm_pin = "vllm-ascend>=0.11.x (V1 engine)"
    vllm_banner = _render_banner(
        framework="vllm-ascend",
        version_pin=vllm_pin,
        provenance=provenance,
        blueprint_sha256=bp_sha,
        sku=sku_profile.sku,
        world_size=world_size,
        verify_flags=vllm_verify,
        target_host=target_host,
    )
    use_codec_vllm = (
        isinstance(sim_launch_config, Mapping)
        and str(sim_launch_config.get("stack") or "").strip().lower() in ("vllm-ascend", "vllm")
        and isinstance(sim_launch_config.get("script"), str)
        and bool(sim_launch_config["script"].strip())
    )
    vllm_codec_verified = False
    vllm_extra_scripts: dict[str, str] | None = None
    if use_codec_vllm and isinstance(sim_launch_config, Mapping):
        vllm_script = _wrap_codec_vllm_script(
            vllm_banner,
            str(sim_launch_config["script"]),
            model_path=model_path,
        )
        vllm_codec_verified = sim_launch_config.get("codec_verified") is True
        raw_scripts = sim_launch_config.get("scripts")
        if isinstance(raw_scripts, Mapping) and len(raw_scripts) > 1:
            vllm_extra_scripts = {}
            for role_key, role_script in raw_scripts.items():
                if not isinstance(role_script, str) or not role_script.strip():
                    continue
                wrapped_role = _wrap_codec_vllm_script(
                    vllm_banner,
                    str(role_script),
                    model_path=model_path,
                )
                role_str = str(role_key)
                if resolved_pd_placement is not None and role_str in resolved_pd_placement:
                    wrapped_role = _inject_pd_role_ports_and_comments(
                        wrapped_role,
                        role=role_str,
                        role_info=resolved_pd_placement[role_str],
                    )
                vllm_extra_scripts[role_str] = wrapped_role
            if vllm_extra_scripts and "prefill" in vllm_extra_scripts:
                vllm_script = vllm_extra_scripts["prefill"]
    else:
        vllm_kv = "auto" if kv_dtype in ("bf16", "fp16") else kv_dtype
        additional_cfg: dict[str, Any] = {}
        if has_mla:
            additional_cfg["enable_mlapo"] = True
        # weight_nz_mode ONLY on A2/A3 integer quant, NEVER on A5!
        vllm_quant = _quant_flag_for_vllm(eff_recipe)
        if sku_profile.architecture in ("A2", "A3") and vllm_quant == "ascend" and "MXFP" not in eff_recipe:
            additional_cfg["weight_nz_mode"] = True

        def _render_analytical_vllm_script(
            *,
            role_vis: str,
            role_tp: int,
            role_dp: int,
            role_ep: int,
            role_pp: int,
            pd_role: str | None = None,
            role_info: Mapping[str, Any] | None = None,
        ) -> str:
            lines = [
                vllm_banner,
                "export VLLM_USE_V1=1",
                f'export ASCEND_RT_VISIBLE_DEVICES="{role_vis}"',
            ]
            if role_tp > 1 or role_ep > 1:
                from mindie_agent.integrations.context import default_hccl_expansion_mode

                mode = default_hccl_expansion_mode(sku_profile.architecture)
                lines.append(f"export HCCL_OP_EXPANSION_MODE={mode}")
            cmd = [
                f"vllm serve {quoted_model}",
                f"  --tensor-parallel-size {role_tp}",
                f"  --data-parallel-size {role_dp}",
            ]
            if role_pp > 1:
                cmd.append(f"  --pipeline-parallel-size {role_pp}")
            if has_moe and role_ep > 1 and role_ep == role_dp * role_tp:
                cmd.append("  --enable-expert-parallel")
            elif has_moe and role_ep > 1:
                lines.append(
                    f"# NOTE: Partial EP={role_ep} (DP*TP={role_dp * role_tp}) requires full EP in vllm-ascend CLI."
                )
            if role_info is not None:
                cmd.append(f"  --port {int(role_info['port'])}")
            if pd_role in ("prefill", "decode"):
                kv_role = "kv_producer" if pd_role == "prefill" else "kv_consumer"
                kv_cfg: dict[str, Any] = {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": kv_role,
                }
                if role_info is not None:
                    kv_cfg["kv_port"] = int(role_info["kv_port"])
                cmd.append(f"  --kv-transfer-config '{json.dumps(kv_cfg, separators=(',', ':'), sort_keys=True)}'")
            cmd.extend(
                [
                    f"  --max-model-len {max_model_len}",
                    f"  --max-num-seqs {batch_per_dp}",
                    f"  --max-num-batched-tokens {t_chunk}",
                    "  --gpu-memory-utilization 0.90",
                    f"  --kv-cache-dtype {vllm_kv}",
                ]
            )
            if vllm_quant is not None:
                cmd.append(f"  --quantization {vllm_quant}")
            cmd.append("  --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'")
            if additional_cfg:
                add_json = json.dumps(additional_cfg, separators=(",", ":"), sort_keys=True)
                cmd.append(f"  --additional-config '{add_json}'")
            lines.append(" \\\n".join(cmd))
            rendered_txt = "\n".join(lines) + "\n"
            if pd_role is not None and role_info is not None:
                return _inject_pd_role_ports_and_comments(rendered_txt, role=pd_role, role_info=role_info)
            return rendered_txt

        if norm_dep_mode == "pd_disaggregated" and resolved_pd_placement is not None:
            vllm_extra_scripts = {}
            for role_key in ("prefill", "decode"):
                rinfo = resolved_pd_placement[role_key]
                r_dies = max(1, int(rinfo["ranks_per_node"]) * int(rinfo["nnodes"]))
                r_tp = min(tp, r_dies)
                while r_tp > 1 and r_dies % r_tp != 0:
                    r_tp -= 1
                r_dp = max(1, r_dies // max(1, r_tp))
                r_ep = r_dp * r_tp if (has_moe and ep > 1) else 1
                vllm_extra_scripts[role_key] = _render_analytical_vllm_script(
                    role_vis=str(rinfo["visible_devices"]),
                    role_tp=r_tp,
                    role_dp=r_dp,
                    role_ep=r_ep,
                    role_pp=1,
                    pd_role=role_key,
                    role_info=rinfo,
                )
            vllm_script = vllm_extra_scripts["prefill"]
        else:
            vllm_script = _render_analytical_vllm_script(
                role_vis=visible_devices,
                role_tp=tp,
                role_dp=dp,
                role_ep=ep,
                role_pp=pp,
                pd_role=(
                    "prefill"
                    if norm_dep_mode == "pd_prefill"
                    else ("decode" if norm_dep_mode == "pd_decode" else None)
                ),
                role_info=None,
            )

    # 2. MindIE-LLM launch sheet (config JSON + shell launcher)
    mindie_verify = (
        ("ModelConfig.moe_ep", "ScheduleConfig.maxPrefillTokens", "ServerConfig.inferMode")
        if has_moe
        else ("ScheduleConfig.maxPrefillTokens", "ServerConfig.inferMode")
    )
    mindie_pin = "MindIE-LLM 2.x / CANN 8.x-9.x"
    mindie_kv_quant = (
        "FP8"
        if sku_profile.architecture == "A5" and kv_dtype in ("fp8", "fp8_e4m3", "mxfp8")
        else ("C8" if kv_dtype in ("int8", "c8") else "none")
    )
    model_cfg_entry: dict[str, Any] = {
        "modelName": str(bp.get("model_id") or "custom-model"),
        "modelWeightPath": model_path,
        "worldSize": world_size,
        "tp": tp,
        "dp": dp,
        "pp": pp,
        "trustRemoteCode": False,
        "kvCacheQuant": mindie_kv_quant,
    }
    if has_moe:
        model_cfg_entry["moe_ep"] = ep
    mindie_config: dict[str, Any] = {
        "_advisor_meta": {
            "provenance": provenance,
            "deployment_mode": norm_dep_mode,
            "blueprint_sha256": bp_sha,
            "target_sku": sku_profile.sku,
            "target_version_pin": mindie_pin,
            "merge_target": "/usr/local/Ascend/mindie/latest/mindie-service/conf/config.json",
        },
        "BackendConfig": {
            "npuDeviceIds": [[int(x) for x in visible_devices.split(",")]],
            "multiNodesInferEnabled": num_nodes > 1,
            "interNodeTLSEnable": True,
        },
        "ModelDeployConfig": {
            "maxSeqLen": max_model_len,
            "maxInputTokenLen": max(1, max_model_len - 128),
            "trunc": False,
            "ModelConfig": [model_cfg_entry],
        },
        "ScheduleConfig": {
            "maxBatchSize": max_num_seqs,
            "maxPrefillBatchSize": min(max_num_seqs, max(1, batch_per_dp)),
            "maxPrefillTokens": t_chunk,
            "supportSelectBatch": True,
            "cacheBlockSize": 128,
        },
    }
    if norm_dep_mode != "colocated":
        mindie_config["ServerConfig"] = {
            "inferMode": "dmi",
            "deployRole": norm_dep_mode,
        }
    mindie_script = "\n".join(
        [
            _render_banner(
                framework="MindIE-LLM",
                version_pin=mindie_pin,
                provenance=provenance,
                blueprint_sha256=bp_sha,
                sku=sku_profile.sku,
                world_size=world_size,
                verify_flags=mindie_verify,
                target_host=target_host,
            ),
            "# Merge launch_mindie_llm_config.json into /usr/local/Ascend/mindie/latest/mindie-service/conf/config.json",
            "export ATB_LLM_HCCL_ENABLE=1",
            "export HCCL_DETERMINISTIC=false",
            "export NPU_MEMORY_FRACTION=0.90",
            f"export ASCEND_RT_VISIBLE_DEVICES={visible_devices}",
            "mindieservice_daemon",
            "",
        ]
    )

    # 3. SGLang launch sheet
    sglang_verify = (
        ("--device npu", "--ep-size", "--kv-cache-dtype")
        if has_moe and ep > 1
        else ("--device npu", "--kv-cache-dtype")
    )
    sglang_pin = "sglang[ascend]>=0.4.x"
    sglang_kv = "fp8_e4m3" if kv_dtype in ("fp8", "fp8_e4m3", "mxfp8") else "auto"
    sglang_cmd = [
        "python3 -m sglang.launch_server",
        f"  --model-path {quoted_model}",
        "  --device npu",
        f"  --tp-size {tp}",
    ]
    if dp > 1:
        sglang_cmd.append(f"  --dp-size {dp}")
    if has_moe and ep > 1:
        sglang_cmd.append(f"  --ep-size {ep}")
    if pp > 1:
        sglang_cmd.append(f"  --pp-size {pp}")
    sglang_cmd.extend(
        [
            f"  --context-length {max_model_len}",
            f"  --max-running-requests {batch_per_dp}",
            f"  --chunked-prefill-size {t_chunk}",
            "  --mem-fraction-static 0.88",
            f"  --kv-cache-dtype {sglang_kv}",
        ]
    )
    if dp > 1:
        sglang_cmd.append("  --enable-dp-attention")
    if norm_dep_mode in ("pd_prefill", "pd_decode"):
        pd_role = "prefill" if norm_dep_mode == "pd_prefill" else "decode"
        sglang_cmd.append(f"  --disaggregation-mode {pd_role}")
        sglang_cmd.append("  --disaggregation-transfer-backend ascend")
    sglang_script = "\n".join(
        [
            _render_banner(
                framework="SGLang",
                version_pin=sglang_pin,
                provenance=provenance,
                blueprint_sha256=bp_sha,
                sku=sku_profile.sku,
                world_size=world_size,
                verify_flags=sglang_verify,
                target_host=target_host,
            ),
            "export SGLANG_USE_MODELSCOPE=false",
            f"export ASCEND_RT_VISIBLE_DEVICES={visible_devices}",
            " \\\n".join(sglang_cmd),
            "",
        ]
    )

    vllm_entry: dict[str, Any] = {
        "target_version_pin": vllm_pin,
        "codec_verified": vllm_codec_verified,
        "verify_flags": list(vllm_verify),
        "filename": "launch_vllm_ascend.sh",
        "script": vllm_script,
    }
    if vllm_extra_scripts:
        script_filenames = {
            role_key: f"launch_vllm_ascend_{_SLUG_RE.sub('_', role_key.lower()).strip('_') or 'role'}.sh"
            for role_key in vllm_extra_scripts
        }
        vllm_entry["filename"] = script_filenames.get("prefill", next(iter(script_filenames.values())))
        vllm_entry["scripts"] = vllm_extra_scripts
        vllm_entry["script_filenames"] = script_filenames
        if resolved_pd_placement is not None:
            vllm_entry["pd_placement"] = resolved_pd_placement

    return {
        "vllm-ascend": vllm_entry,
        "MindIE-LLM": {
            "target_version_pin": mindie_pin,
            "codec_verified": False,
            "verify_flags": list(mindie_verify),
            "filename": "launch_mindie_llm.sh",
            "config_filename": "launch_mindie_llm_config.json",
            "config_json": mindie_config,
            "script": mindie_script,
        },
        "SGLang": {
            "target_version_pin": sglang_pin,
            "codec_verified": False,
            "verify_flags": list(sglang_verify),
            "filename": "launch_sglang.sh",
            "script": sglang_script,
        },
    }


def _bound_advisor_report_under_64k(report: dict[str, Any]) -> str:
    """Serialize `advisor_report.v1.json` strictly bounded under SUMMARY_MAX_BYTES (64 KiB)."""
    encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if len(encoded.encode("utf-8")) < SUMMARY_MAX_BYTES:
        return encoded
    trimmed = dict(report)
    feasible = list(trimmed.get("feasible_strategies") or [])
    trimmed["infeasible_sample"] = list(trimmed.get("infeasible_sample") or [])[:4]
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
                    if art_path.is_file():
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
    stack: str = "vllm-ascend",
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
    validate_workflow_model_target(
        model,
        host=clean_host,
        allow_unverified_model=bool(allow_unverified_model),
        error_factory=lambda msg, *, error_code, remediation=None: AdvisorUsageError(
            msg, error_code=error_code, remediation=remediation
        ),
    )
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
    _resolve_kv_bytes(kv_dtype, "bf16")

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
    if not math.isfinite(hbm_ceiling) or not (0.10 <= hbm_ceiling <= 1.0):
        raise AdvisorUsageError(
            f"hbm_safety_ceiling must be within [0.10, 1.0], got {hbm_ceiling!r}",
            error_code="INVALID_HBM_CEILING",
        )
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
            description="Per-rank HBM attribution (<= 0.90 filter) and causal topology ranking",
        ),
        StageSpec(
            stage_id="launch_sheets",
            stage_order=2,
            depends_on=("hbm_and_rank",),
            description="Emit <64 KiB advisor_report.v1.json and vllm-ascend/MindIE-LLM/SGLang sheets",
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


def _resolve_phase_b_launch_config(
    *,
    bp_dict: Mapping[str, Any],
    sku_profile: SkuProfile,
    rec: Mapping[str, Any],
    ranked: Mapping[str, Any],
    model_path: str,
    deployment_mode: str,
    num_cards: int,
    num_nodes: int = 1,
    max_model_len: int,
) -> tuple[Mapping[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Return codec-verified `vllm-ascend` launch config & PD placement via lazy `sim_bridge.render_sim_launch_config`."""
    existing = ranked.get("sim_launch_config")
    sim_causal = ranked.get("sim_causal_ranking")
    best_base: dict[str, Any] = {}
    if isinstance(sim_causal, Mapping) and isinstance(sim_causal.get("best_configuration"), Mapping):
        best_base = dict(sim_causal["best_configuration"])

    pd_placement: dict[str, Any] | None = None
    placement_warnings: list[str] = []
    if deployment_mode == "pd_disaggregated":
        pd_placement, runtime_binding, placement_warnings = _compute_pd_placement(
            best_base,
            num_cards=num_cards,
            num_nodes=num_nodes,
            model_path=model_path,
        )
    else:
        visible_devices = ",".join(str(i) for i in range(max(1, num_cards)))
        runtime_binding = {
            "model_path": model_path,
            "ascend_rt_visible_devices": visible_devices,
        }

    sim_bridge = _load_sim_bridge()
    hbm = rec.get("hbm") if isinstance(rec.get("hbm"), Mapping) else {}
    batch_per_dp = int(hbm.get("batch_per_dp") or 1)
    kv_dtype = str(hbm.get("kv_dtype") or "auto")
    vllm_kv = "auto" if kv_dtype in ("bf16", "fp16") else kv_dtype

    best_base.update(
        {
            "model_name": str(bp_dict.get("model_id") or "custom-model"),
            "model_ref": model_path,
            "sku": sku_profile.sku,
            "deployment_mode": deployment_mode,
            "max_model_len": int(max_model_len),
            "max_num_seqs": batch_per_dp,
            "kv_cache_dtype": vllm_kv,
        }
    )
    best_base.setdefault(
        "parallel",
        {
            "tp": int(rec["tp"]),
            "dp": int(rec["dp"]),
            "ep": int(rec["ep"]),
            "pp": int(rec["pp"]),
        },
    )
    plan_payload: dict[str, Any] = {
        "model": str(bp_dict.get("model_id") or "custom-model"),
        "model_ref": model_path,
        "sku": sku_profile.sku,
        "deployment_mode": deployment_mode,
        "max_model_len": int(max_model_len),
        "max_num_seqs": batch_per_dp,
        "kv_cache_dtype": vllm_kv,
        "recommended_deployment": {"best_configuration": best_base},
    }
    try:
        rendered = sim_bridge.render_sim_launch_config(
            plan_payload,
            stack="vllm-ascend",
            runtime_binding=runtime_binding,
        )
        if isinstance(rendered, Mapping):
            return rendered, pd_placement, [*placement_warnings, *list(rendered.get("warnings") or ())]
    except TimeoutError:
        raise
    except MindieCoreError as exc:
        if exc.error_code == "DEV_ZERO_CTX_VIOLATION":
            raise
        return (existing if isinstance(existing, Mapping) else None), pd_placement, [
            *placement_warnings,
            f"sim_launch_codec_fallback:{exc.error_code}:{exc}",
        ]
    except Exception as exc:
        return (existing if isinstance(existing, Mapping) else None), pd_placement, [
            *placement_warnings,
            f"sim_launch_codec_fallback:{type(exc).__name__}:{exc}",
        ]
    return (existing if isinstance(existing, Mapping) else None), pd_placement, placement_warnings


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
                sim_timeout_s=sim_timeout_s,
            )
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
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=(art,),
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
            engine_tier = str(ranked.get("engine_tier") or _ENGINE_TIER_PHASE_A)
            provenance = str(ranked.get("provenance") or _PROVENANCE_PHASE_A)
            dep_mode = str(ranked.get("deployment_mode") or params.get("deployment_mode") or "colocated")
            sim_causal = ranked.get("sim_causal_ranking")
            causal_infeasible = (
                engine_tier == _ENGINE_TIER_PHASE_B_INFEASIBLE
                or ranked.get("feasible") is False
                or (isinstance(sim_causal, Mapping) and sim_causal.get("feasible") is False)
            )
            if causal_infeasible:
                rec = None
                if engine_tier == _ENGINE_TIER_PHASE_B:
                    engine_tier = _ENGINE_TIER_PHASE_B_INFEASIBLE
            infeasible_reason = (
                str(
                    ranked.get("infeasible_reason")
                    or (sim_causal.get("infeasible_reason") if isinstance(sim_causal, Mapping) else None)
                    or "causal_solver_no_feasible_deployment"
                )
                if (causal_infeasible or rec is None)
                else None
            )
            artifacts = []
            launch_warnings: list[str] = []
            written_script_files: list[str] = []

            sheets: dict[str, dict[str, Any]] = {}
            if rec is not None and not causal_infeasible:
                sim_launch_cfg: Mapping[str, Any] | None = None
                pd_placement: dict[str, Any] | None = None
                if engine_tier == _ENGINE_TIER_PHASE_B:
                    sim_launch_cfg, pd_placement, launch_warnings = _resolve_phase_b_launch_config(
                        bp_dict=bp_dict,
                        sku_profile=sku_profile,
                        rec=rec,
                        ranked=ranked,
                        model_path=launch_model_path,
                        deployment_mode=dep_mode,
                        num_cards=int(params["num_cards"]),
                        num_nodes=int(params["num_nodes"]),
                        max_model_len=int(params["max_model_len"]),
                    )
                sheets = render_launch_sheets(
                    bp_dict,
                    sku_profile,
                    rec,
                    model_path=launch_model_path,
                    max_model_len=int(params["max_model_len"]),
                    max_num_seqs=int(params["max_num_seqs"]),
                    num_nodes=int(params["num_nodes"]),
                    provenance=provenance,
                    deployment_mode=dep_mode,
                    sim_launch_config=sim_launch_cfg,
                    pd_placement=pd_placement,
                )
                for fw_name, sheet in sheets.items():
                    fw_slug = fw_name.lower().replace("-", "_")
                    role_scripts = sheet.get("scripts")
                    role_filenames = sheet.get("script_filenames")
                    if (
                        isinstance(role_scripts, Mapping)
                        and isinstance(role_filenames, Mapping)
                        and len(role_scripts) > 1
                    ):
                        script_paths_map: dict[str, str] = {}
                        for role_key, role_text in role_scripts.items():
                            role_str = str(role_key)
                            fname = str(
                                role_filenames.get(role_str)
                                or f"launch_{fw_slug}_{_SLUG_RE.sub('_', role_str.lower()).strip('_') or 'role'}.sh"
                            )
                            spath = ctx.work_dir / fname
                            atomic_write_text(spath, str(role_text), mode=0o755)
                            _mirror_out_file(out_dir, fname, str(role_text), mode=0o755)
                            written_script_files.append(fname)
                            script_paths_map[role_str] = str((out_dir / fname) if out_dir is not None else spath)
                            artifacts.append(
                                ctx.register_artifact(
                                    name=fname,
                                    path=spath,
                                    kind=f"launch_sheet_{fw_slug}_{role_str.lower()}",
                                )
                            )
                        sheet["script_paths"] = script_paths_map
                    else:
                        script_name = str(sheet["filename"])
                        script_text = str(sheet["script"])
                        script_path = ctx.work_dir / script_name
                        atomic_write_text(script_path, script_text, mode=0o755)
                        _mirror_out_file(out_dir, script_name, script_text, mode=0o755)
                        written_script_files.append(script_name)
                        artifacts.append(
                            ctx.register_artifact(
                                name=script_name,
                                path=script_path,
                                kind=f"launch_sheet_{fw_slug}",
                            )
                        )
                    if "config_json" in sheet and "config_filename" in sheet:
                        cfg_name = str(sheet["config_filename"])
                        cfg_text = (
                            json.dumps(sheet["config_json"], indent=2, sort_keys=True, ensure_ascii=False)
                            + "\n"
                        )
                        cfg_path = ctx.work_dir / cfg_name
                        atomic_write_text(cfg_path, cfg_text, mode=0o600)
                        _mirror_out_file(out_dir, cfg_name, cfg_text)
                        artifacts.append(
                            ctx.register_artifact(
                                name=cfg_name,
                                path=cfg_path,
                                kind="launch_config_mindie_llm",
                            )
                        )

            cal_overlay = ranked.get("calibration_overlay")
            if not isinstance(cal_overlay, Mapping):
                cal_overlay = _empty_calibration_overlay(sku_profile.sku)
            report_warnings = _dedupe_strings(
                bp_dict.get("warnings"),
                sku_profile.warnings,
                ranked.get("warnings"),
                cal_overlay.get("warnings"),
                launch_warnings,
            )
            report_feasible = (rec is not None) and (not causal_infeasible)
            report: dict[str, Any] = {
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
                "workload": {
                    "max_model_len": int(params["max_model_len"]),
                    "max_num_seqs": int(params["max_num_seqs"]),
                    "deployment_mode": dep_mode,
                },
                "calibration_overlay": dict(cal_overlay),
                "offload": ranked.get("offload"),
                "sim_causal_ranking": ranked.get("sim_causal_ranking"),
                "sim_fallback_reason": ranked.get("sim_fallback_reason"),
                "evaluated_count": ranked["evaluated_count"],
                "feasible_count": 0 if not report_feasible else ranked["feasible_count"],
                "infeasible_count": ranked["infeasible_count"],
                "recommended": rec,
                "feasible_strategies": [] if not report_feasible else list(ranked.get("feasible_strategies") or [])[:8],
                "infeasible_sample": list(ranked.get("infeasible_sample") or [])[:4],
                "launch_sheets": sheets,
                "launch_skipped_reason": infeasible_reason if not report_feasible else None,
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
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=tuple(artifacts),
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
    stack: str = "vllm-ascend",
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
    if (
        not opts.dry_run and not host and isinstance(model, str) and not model.endswith(".json")
        and not any(sep in model for sep in ("/", "\\", ":")) and not Path(model).exists()
    ):
        resolve_model_spec(model, host=host, remote_runner=remote_runner)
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

    offload_policy: Any = None
    offload_decision: Any = None
    if eff_use_sim is not False and not opts.dry_run:
        from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
        from mindie_agent.offload.router import route_workload

        offload_policy = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="workflow",
            command_name="model-advisor",
            target=str(target or "auto"),
            force_local=bool(force_local),
            work_units=4,
            outer_timeout_s=max(_resolve_sim_worker_timeout_s(sim_timeout_s) + 15.0, 30.0),
        )
        offload_decision = route_workload(
            offload_policy,
            local_probe=local_probe,
            machines=offload_machines,
        )

    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
    executor = _make_advisor_executor(
        sku_profile=sku_prof,
        out_dir=resolved_out,
        remote_runner=remote_runner,
        calibration_bundle=eff_bundle,
        auto_discovered_calibration=auto_disc,
        offload_decision=offload_decision,
        offload_policy=offload_policy,
        offload_remote_runner=offload_remote_runner,
        sim_timeout_s=sim_timeout_s,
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
    dep_mode_val = str(kwargs.get("deployment_mode", meta["deployment_mode"]))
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
        model=str(meta["model"]),
        host=meta.get("host"),
        sku=meta["sku"],
        sku_memory_gb=meta["sku_memory_gb"],
        num_cards=meta["num_cards"],
        num_nodes=meta["num_nodes"],
        max_model_len=meta["max_model_len"],
        max_num_seqs=meta["max_num_seqs"],
        dtype=meta["dtype"],
        quant=meta["quant"],
        kv_dtype=meta["kv_dtype"],
        stack=meta["stack"],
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
        stack=str(params.get("stack", "vllm-ascend")),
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
            result = sim_bridge.rank_sim_advisor_strategies(
                req_doc["blueprint"],
                sku=str(req_doc["sku"]),
                deployment_mode=str(req_doc["deployment_mode"]),
                stack=str(req_doc["stack"]),
                calibration_bundle=effective_cal_bundle,
                allow_cross_sku_overlay=bool(req_doc.get("allow_cross_sku_overlay", False)),
                stack_representable_only=bool(req_doc.get("stack_representable_only", False)),
                render_launch=bool(req_doc.get("render_launch", True)),
                runtime_binding=req_doc.get("runtime_binding"),
                **sim_kw,
            )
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
