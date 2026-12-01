# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure per-die memory ledger projection from canonical ``DieResidentReceipt``.

[Role] Project ``Memory.cache_ledger_projection`` (``DieResidentReceipt`` +
  ``HybridPoolReceipt``) and canonical ``stage_weight_terms`` into the frozen
  ``MemoryCalculatorLedger`` consumed by ``ExportBundle``, ``agent_brief``, and
  Sheet 3 (``Memory_Quant_Calculator``).
[Invariants] Strictly pure analytical projection over ``Case`` and ``Memory``:
  every stage weight, cache, workspace, reserve, usable HBM, and total HBM
  field satisfies exact 0 B multi-key bijection with the bottleneck die's
  ``DieResidentReceipt``. Fixed per-die static C8 channel scales are never
  divided by or multiplied by concurrency; hardware ISA legality is enforced
  upfront via ``validate_quant_for_hardware``; zero shadow HBM calculators and
  zero AG014 model-name branches.
[Timeouts & Locks] Single-pass O(Unique Weight Terms + Legal Dtypes x Layers)
  in-memory arithmetic; no locks or I/O.
[Side-Effect Policy] Read-only over caller ``Case`` instances.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE, layer_cache_components
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.npu_checkpoints import (
    NpuCheckpointSpec,
    classify_weight_tensor_quant,
    normalize_hw_family,
    resolve_default_checkpoint,
    validate_quant_for_hardware,
)
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.catalog.weight_terms import (
    WeightTerm,
    _sharded_shape,
    term_bytes,
    term_payload_bytes,
)
from mindie_agent.sim.catalog.weights import _expand_resident_terms, stage_weight_terms
from mindie_agent.sim.prediction.capacity import Memory, prepared_weight_bytes
from mindie_agent.sim.prediction.capacity.residency import resolve_ledger_workspace_tokens
from mindie_agent.sim.prediction.operators.sparse_indexer.sparse_kv_offload import HOST_BUFFER_POOLS
from mindie_agent.sim.schema.bench_matrix import HbmAdmissibilityReceipt, PhaseKind
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.memory import (
    _PREPARED_WEIGHT_GROUP,
    BF16_BYTES,
    FP32_BYTES,
    KV_DTYPE_SENSITIVE_COMPONENTS,
    MXFP_GROUP_SIZE,
    WEIGHT_QUANT_FORMATS,
    CacheLedgerProjection,
    CacheLedgerRow,
    MemoryCalculatorLedger,
    StageBudgetRow,
    WeightLedgerRow,
    _weight_format_storage_spec,
)
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.stack import PreparedWeightSpec

KV_QUANT_GROUP_SIZE = 128
MIN_DENOM_EPS = 1e-9
QUANT_RULE_CHECKPOINT_IGNORE = "CheckpointIgnoreBF16"
QUANT_RULE_FIXED_BF16 = "FixedBF16"
QUANT_RULE_FIXED_FP32 = "FixedFP32"
QUANT_RULE_FOLLOW_PRESET = "FollowPreset"
QUANT_RULE_PRESET_LINEAR_FP8 = "PresetLinearFP8"
QUANT_RULE_PRESET_LINEAR_W8A8 = "PresetLinearW8A8"
#: Canonical KV-cache effective element widths (bytes/element) for format queries.
C8_CACHE_WIDTH_BYTES = 1.0 + float(FP32_BYTES) / float(KV_QUANT_GROUP_SIZE)
GQA_STATIC_C8_CACHE_WIDTH_BYTES = 1.0
FP8_CACHE_WIDTH_BYTES = 1.0 + float(BF16_BYTES) / float(KV_QUANT_GROUP_SIZE)
MXFP8_CACHE_WIDTH_BYTES = 1.0 + 1.0 / float(MXFP_GROUP_SIZE)

#: Cache components whose byte width responds to target KV cache dtype overrides.
_GQA_CACHE_COMPONENTS = frozenset({"gqa_kv", "window"})
_FIXED_PER_DIE_COMPONENTS = frozenset({"c8_static_channel_scale"})
_NON_TOKEN_SCALED_COMPONENTS = frozenset({
    "window", "recurrent_state", "conv_state", "ple_conv_state", "replay_records",
    "state_transient", "compressor_state", "index_compressor_state",
    "index_pool_tail", "draft_state", "page_group_reserve", "page_metadata",
    "c8_static_channel_scale",
})
_COMPONENT_DISPLAY_ORDER = (
    "gqa_kv", "mla_kv", "window", "compressed_kv",
    "index_k", "index_pool_tail", "compressor_state", "index_compressor_state",
    "recurrent_state", "conv_state", "ple_conv_state",
    "replay_records", "state_transient",
    "draft_kv", "draft_state",
    "dcp_dp_cohort_kv", "dcp_dp_cohort_index", "dcp_dp_cohort_draft",
    "page_group_reserve", "page_group_reserve_seq", "page_metadata",
    "c8_static_channel_scale",
)
_ENGRAM_CATEGORIES = frozenset({"engram_table", "ple_table"})
_VISION_CATEGORIES = frozenset({"vision", "projector", "vision_pos", "image_token"})
_VISION_NAME_PREFIXES = ("vision_", "aligner_", "merger_", "projector_", "image_")
_EXPERT_CATEGORIES = frozenset({"expert", "routed_expert", "moe.routed"})
_FIXED_FP32_CATEGORIES = frozenset({
    "param_fp32", "conv_weight_f32", "a_log", "dt_bias", "norm_f32",
    "compressor_fp32_runtime", "mhc", "ape",
})
_FIXED_BF16_CATEGORIES = frozenset({
    "norm", "embedding", "lm_head", "router", "router_bias",
    "engram_table", "ple_table", "vision", "projector",
    "vision_pos", "image_token", "conv_weight_bf16", "linear_param_bf16",
    "compressor_bf16_runtime", "dspark_input",
})
_FLOAT16_FORMATS = frozenset({"bf16", "fp16", "bfloat16", "float16"})
_MXFP8_KV_TAG = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
_WEIGHT_QUANT_ALIASES: dict[str, str] = {
    "bf16": "BF16",
    "bfloat16": "BF16",
    "fp16": "BF16",
    "float16": "BF16",
    "fp32": "FP32",
    "float32": "FP32",
    "fp8": "FP8",
    "fp8_e4m3": "FP8",
    "fp8_e5m2": "FP8",
    "w8a8": "W8A8",
    "w8a8_dynamic": "W8A8",
    "w8a8_mix": "W8A8",
    "int8": "INT8",
    "w4a16": "W4A16",
    "compressed_tensors_w4a16": "W4A16",
    "w4a16_compressed": "W4A16",
    "w4a16_awq": "W4A16",
    "w4a16_gptq": "W4A16",
    "w4a8": "W4A8",
    "w4a8_dynamic": "W4A8",
    "int4": "INT4",
    "mxfp8": "MXFP8",
    "w8a8_mxfp8": "MXFP8",
    "mxfp4": "MXFP4",
    "w4a8_mxfp4": "MXFP4",
    "w4a4_mxfp4": "MXFP4",
    "fp4_e2m1": "MXFP4",
}
_CACHE_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "BF16",
    "bfloat16": "BF16",
    "fp16": "BF16",
    "float16": "BF16",
    "int8": "C8",
    "c8": "C8",
    "kv_c8": "C8",
    "fa3_c8": "C8",
    "faquant": "C8",
    "fa_quant": "C8",
    "fp8": "FP8",
    "fp8_e4m3": "FP8",
    "fp8_e5m2": "FP8",
    "mxfp8": "MXFP8",
    "qk_mxfp8_dynamic_v_mxfp8_per_channel": "MXFP8",
}
_CANONICAL_CACHE_TO_KV_DTYPE: dict[str, str] = {
    "BF16": "bf16",
    "C8": "int8",
    "FP8": "fp8_e4m3",
    "MXFP8": "fp8_e4m3",
}
_W4A16_SCALE_BYTES = 2 * BF16_BYTES
_HW_FAMILY_A5 = "a5"
_HW_FAMILY_A23 = frozenset({"a2", "a3"})
_DEFAULT_CONCURRENCY = 1
_MAX_HBM_CONCURRENCY_SEARCH_CAP = 1_000_000


def _is_ple_category(cat: str) -> bool:
    low = str(cat or "").lower()
    return low == "ple" or low.endswith("_ple")


def _is_vision_term(term: WeightTerm) -> bool:
    cat = str(term.category or "").lower()
    name = str(term.name or "").lower()
    return cat in _VISION_CATEGORIES or name.startswith(_VISION_NAME_PREFIXES)


def evaluate_weight_storage_bytes(
    local_rows: int,
    local_cols: int,
    quant_format: str,
    *,
    repeats: int = 1,
    scale_bytes_per_group: int | None = None,
) -> tuple[int, int, int, int]:
    """Exact closed-form integer ``(payload, mx_scale, channel_aux, total)`` bytes."""
    fmt = _canonicalize_weight_quant_override(quant_format)
    if fmt not in WEIGHT_QUANT_FORMATS:
        raise ModelingError(f"unsupported_weight_quant_format:{quant_format!r}")
    spec = _weight_format_storage_spec(fmt)
    rows = max(0, int(local_rows))
    cols = max(0, int(local_cols))
    rep = max(0, int(repeats))
    if rows == 0 or cols == 0 or rep == 0:
        return 0, 0, 0, 0
    elem_bytes = float(spec["bytes"])
    payload_row = int(math.ceil(cols * elem_bytes))
    payload = rows * payload_row * rep
    group = int(spec["group"])
    scale_unit = int(spec["scale"]) if scale_bytes_per_group is None else int(scale_bytes_per_group)
    scale = (
        rows * int(math.ceil(cols / float(group))) * scale_unit * rep
        if group > 0 and scale_unit > 0 else 0
    )
    aux = rows * int(spec["aux"]) * rep
    return payload, scale, aux, payload + scale + aux


def _canonicalize_weight_quant_override(raw: str) -> str:
    low = str(raw or "BF16").strip().lower()
    return _WEIGHT_QUANT_ALIASES.get(low, low.upper())


def _canonicalize_cache_dtype_override(raw: str) -> str:
    low = str(raw or "BF16").strip().lower()
    if low in _CACHE_DTYPE_ALIASES:
        return _CACHE_DTYPE_ALIASES[low]
    if "mxfp8" in low:
        return "MXFP8"
    if "fp8" in low:
        return "FP8"
    if "int8" in low or "c8" in low or "faquant" in low or "fa_quant" in low:
        return "C8"
    return "BF16"


def _normalize_quant_preset(quant: QuantSpec | None, fallback: str = "BF16") -> str:
    if quant is None:
        return fallback
    name = str(quant.name or "").strip().lower()
    exp_fmt = str(quant.expert_weight_format or "").strip().lower()
    w_fmt = str(quant.weight_format or "").strip().lower()
    act_fmt = str(quant.activation_format or "").strip().lower()
    scale_fmt = str(quant.scale_format or "").strip().lower()
    block = tuple(quant.weight_block or ())
    if "w4a16" in name or (exp_fmt == "int4" and act_fmt in _FLOAT16_FORMATS) or (
        w_fmt == "int4" and act_fmt in _FLOAT16_FORMATS
    ):
        return "W4A16"
    if "mxfp4" in name or exp_fmt in {"fp4_e2m1", "mxfp4"} or w_fmt in {"fp4_e2m1", "mxfp4"}:
        return "MXFP4"
    if "mxfp8" in name or (scale_fmt == "fp8_e8m0" and block == (1, MXFP_GROUP_SIZE)):
        return "MXFP8"
    if "w4a8" in name or exp_fmt == "int4" or w_fmt == "int4":
        return "W4A8"
    if "w8a8" in name or exp_fmt == "int8" or w_fmt == "int8":
        return "W8A8"
    if "fp8" in name or exp_fmt.startswith("fp8") or w_fmt.startswith("fp8"):
        return "FP8"
    return _canonicalize_weight_quant_override(w_fmt or fallback)


def _normalize_cache_dtype(model: Any) -> str:
    meta = dict(getattr(model, "metadata", ()) or ())
    tag = str(meta.get("kv_cache_tag") or "").strip().lower()
    if "mxfp8" in tag:
        return "MXFP8"
    quant = getattr(model, "quant", None)
    raw = str(
        (getattr(quant, "kv_dtype", "") if quant is not None else "")
        or getattr(model, "kv_dtype", "")
        or "bf16"
    ).strip().lower()
    return _canonicalize_cache_dtype_override(raw)


def _model_has_mla(model: Any) -> bool:
    return any(
        getattr(lp, "attention", "") == "mla"
        for lp in getattr(model, "layer_plans", ())
    )


def _cache_dtype_width_bytes(dtype: str, *, is_gqa: bool) -> float:
    norm = _canonicalize_cache_dtype_override(dtype)
    if norm == "BF16":
        return float(BF16_BYTES)
    if norm == "MXFP8":
        return MXFP8_CACHE_WIDTH_BYTES
    if norm == "FP8":
        return FP8_CACHE_WIDTH_BYTES
    return GQA_STATIC_C8_CACHE_WIDTH_BYTES if is_gqa else C8_CACHE_WIDTH_BYTES


def _cache_dtype_override_ratio(
    model: Any, target_dtype: str, *, component: str = "",
) -> float:
    base_dtype = _normalize_cache_dtype(model)
    is_gqa = (
        component in _GQA_CACHE_COMPONENTS
        if component else (not _model_has_mla(model))
    )
    base_w = _cache_dtype_width_bytes(base_dtype, is_gqa=is_gqa)
    target_w = _cache_dtype_width_bytes(target_dtype, is_gqa=is_gqa)
    return target_w / max(base_w, MIN_DENOM_EPS)


def stage_layer_counts(case: Case) -> tuple[int, ...]:
    p = case.runtime.parallel
    part = case.runtime.pp_layer_partition
    if part:
        return tuple(int(v) for v in part)
    total = int(case.model.layers)
    return tuple(total // p.pp + (1 if st < total % p.pp else 0) for st in range(p.pp))


def _case_with_weight_quant(
    case: Case,
    resolved_wq: str,
    *,
    apply_preset_to_ignored: bool,
) -> Case:
    base_q = require_model_quant(case.model)
    exclusions = () if apply_preset_to_ignored else tuple(base_q.exclusions)
    preset_map = {
        "BF16": "bf16",
        "W8A8": "w8a8_dynamic",
        "W4A8": "w4a8_dynamic",
        "MXFP8": "w8a8_mxfp8",
        "MXFP4": "w4a8_mxfp4",
    }
    if resolved_wq in preset_map:
        preset = quant_preset(preset_map[resolved_wq])
        eff_excl = () if resolved_wq == "BF16" else (exclusions or tuple(preset.exclusions))
        if apply_preset_to_ignored:
            eff_excl = ()
        new_q = replace(
            preset,
            kv_dtype=base_q.kv_dtype,
            index_dtype=base_q.index_dtype,
            native_format=base_q.native_format,
            exclusions=eff_excl,
        )
    elif resolved_wq == "W4A16":
        new_q = QuantSpec(
            "w4a16", weight_format="bf16", activation_format="bf16",
            expert_weight_format="int4", kv_dtype=base_q.kv_dtype,
            index_dtype=base_q.index_dtype, native_format=base_q.native_format,
            weight_block=(1, MXFP_GROUP_SIZE), scale_format="bf16",
            scale_bytes=float(_W4A16_SCALE_BYTES), exclusions=exclusions,
        )
    elif resolved_wq == "FP8":
        new_q = QuantSpec(
            "fp8", weight_format="fp8_e4m3", activation_format="fp8_e4m3",
            expert_weight_format="fp8_e4m3", kv_dtype=base_q.kv_dtype,
            index_dtype=base_q.index_dtype, native_format=base_q.native_format,
            exclusions=exclusions,
        )
    else:
        return case
    return replace(case, model=replace(case.model, quant=new_q))


def _case_with_cache_dtype(case: Case, target_dtype: str) -> Case:
    """Re-resolve full model cache ABI metadata and ``QuantSpec.kv_dtype`` for ``target_dtype``."""
    canon = _canonicalize_cache_dtype_override(target_dtype)
    kv_dt = _CANONICAL_CACHE_TO_KV_DTYPE.get(canon, "bf16")
    base_q = require_model_quant(case.model)
    new_q = replace(base_q, kv_dtype=kv_dt)
    meta = dict(case.model.metadata)
    if canon == "MXFP8":
        meta["kv_cache_tag"] = _MXFP8_KV_TAG
    else:
        meta.pop("kv_cache_tag", None)
    if canon != _normalize_cache_dtype(case.model):
        # Clear pinned static row-width overrides that belong only to the original dtype.
        meta.pop("cache_representations", None)
    new_model = replace(
        case.model,
        quant=new_q,
        kv_dtype=kv_dt,
        metadata=tuple(sorted(meta.items())),
    )
    return replace(case, model=new_model)


def _hw_cache_dtype_candidates(case: Case, active_dtype: str) -> tuple[str, ...]:
    hw_family = normalize_hw_family(str(getattr(case.machine, "sku", "") or getattr(case.machine, "arch_family", "")))
    if hw_family in _HW_FAMILY_A23:
        base = ["BF16", "C8"]
    elif hw_family == _HW_FAMILY_A5:
        base = ["BF16", "FP8"]
    else:
        base = ["BF16", "C8", "FP8"]
    if active_dtype not in base:
        base.append(active_dtype)
    return tuple(base)


def _resolve_shard_axis_and_rule(
    term: WeightTerm,
    placed_parallel: Any,
    global_rows: int,
    global_cols: int,
    local_rows: int,
    local_cols: int,
) -> tuple[int, str]:
    del placed_parallel
    shard = str(term.shard or "replicated")
    if local_rows < global_rows and local_cols == global_cols:
        return 0, f"{shard} (row/{max(1, global_rows // max(1, local_rows))})"
    if local_cols < global_cols and local_rows == global_rows:
        return 1, f"{shard} (col/{max(1, global_cols // max(1, local_cols))})"
    if local_rows < global_rows and local_cols < global_cols:
        return 0, f"{shard} (2d)"
    return -1, shard


def _weight_group_label(category: str, name: str = "") -> str:
    low_c = str(category or "").lower()
    low_n = str(name or "").lower()
    if low_c in _VISION_CATEGORIES or low_n.startswith(_VISION_NAME_PREFIXES):
        return "Vision / Multimodal"
    if low_c in _ENGRAM_CATEGORIES or _is_ple_category(low_c):
        return "Engram / PLE Memory"
    if low_c in {"embedding", "lm_head", "norm", "norm_f32", "mhc", "ape", "param_fp32"}:
        return "Embedding / Norm / Head"
    if low_c in _EXPERT_CATEGORIES:
        return "MoE Routed Experts"
    if low_c in {"shared_expert", "moe.shared"}:
        return "MoE Shared Experts"
    if low_c in {"router", "router_bias"}:
        return "MoE Router"
    if low_c in {"dense_mlp", "dense_ffn", "ffn"} or low_c.startswith("dense_mlp."):
        return "Dense FFN"
    if "draft" in low_c or "dspark" in low_c or "mtp" in low_c:
        return "Speculative Draft"
    if "linear" in low_c or "kda" in low_c or "gdn" in low_c or "conv" in low_c or "a_log" in low_c or "dt_bias" in low_c:
        return "Linear Attention (KDA / GDN)"
    if "mla" in low_c or "indexer" in low_c or ("attn" in low_c and "attn_res" not in low_c) or "compressor" in low_c:
        return "Attention / MLA"
    return "Embedding / Norm / Head"


def _classify_term_format_and_rule(
    term: WeightTerm,
    quant: QuantSpec,
    resolved_wq: str,
    hw_family: str,
    checkpoint: NpuCheckpointSpec | None,
    apply_preset_to_ignored: bool,
) -> tuple[str, str, bool, str]:
    """Return ``(quant_format, quant_rule, is_excluded, note)`` for one term."""
    cat = str(term.category or "").lower()
    eff_quant = term.runtime_quant or term.quant or quant
    linear_rule = (
        QUANT_RULE_PRESET_LINEAR_W8A8
        if hw_family in _HW_FAMILY_A23 else QUANT_RULE_PRESET_LINEAR_FP8
    )
    rt_dtype = str(term.runtime_dtype or "").strip().lower()
    if cat in _FIXED_FP32_CATEGORIES or rt_dtype == "fp32":
        return "FP32", QUANT_RULE_FIXED_FP32, False, "FP32 fixed"
    if cat in _FIXED_BF16_CATEGORIES or _is_vision_term(term) or rt_dtype in _FLOAT16_FORMATS:
        return "BF16", QUANT_RULE_FIXED_BF16, False, "BF16 fixed"

    raw_fmt = str(eff_quant.format_for(term.category)).strip().lower()
    is_excluded = (not apply_preset_to_ignored) and (
        str(term.category) in eff_quant.exclusions or raw_fmt in _FLOAT16_FORMATS
    )
    if checkpoint is not None and not apply_preset_to_ignored:
        ckpt_cls = classify_weight_tensor_quant(term.category, checkpoint)
        if str(getattr(ckpt_cls, "weight_format", "") or "").lower() in _FLOAT16_FORMATS and raw_fmt in _FLOAT16_FORMATS:
            is_excluded = True

    if raw_fmt in _FLOAT16_FORMATS:
        if resolved_wq != "BF16" and cat not in _FIXED_BF16_CATEGORIES:
            return "BF16", QUANT_RULE_CHECKPOINT_IGNORE, True, "checkpoint ignore"
        return "BF16", QUANT_RULE_FOLLOW_PRESET, False, ""

    if raw_fmt == "fp4_e2m1":
        return "MXFP4", QUANT_RULE_FOLLOW_PRESET, False, ""
    if raw_fmt == "int4":
        if str(eff_quant.activation_format or "").strip().lower() in _FLOAT16_FORMATS or resolved_wq == "W4A16":
            return "W4A16", QUANT_RULE_FOLLOW_PRESET, False, ""
        return "W4A8", QUANT_RULE_FOLLOW_PRESET, False, ""
    if raw_fmt == "int8":
        rule = QUANT_RULE_FOLLOW_PRESET if cat in _EXPERT_CATEGORIES else linear_rule
        return "W8A8", rule, is_excluded, ""
    if raw_fmt.startswith("fp8"):
        is_mx = str(eff_quant.scale_format or "").lower() == "fp8_e8m0" and tuple(eff_quant.weight_block or ()) == (1, MXFP_GROUP_SIZE)
        fmt = "MXFP8" if is_mx else "FP8"
        rule = QUANT_RULE_FOLLOW_PRESET if cat in _EXPERT_CATEGORIES else linear_rule
        return fmt, rule, is_excluded, ""
    return _canonicalize_weight_quant_override(raw_fmt), QUANT_RULE_FOLLOW_PRESET, is_excluded, ""


def _describe_quant_display(
    resolved_wq: str,
    weight_rows: Sequence[WeightLedgerRow],
) -> str:
    if resolved_wq == "BF16":
        return "BF16 (Full Precision)"
    routed_fmts = {r.quant_format for r in weight_rows if r.category in _EXPERT_CATEGORIES}
    non_routed_linear = [
        r for r in weight_rows
        if r.category not in _EXPERT_CATEGORIES
        and r.category not in _FIXED_BF16_CATEGORIES
        and r.category not in _FIXED_FP32_CATEGORIES
        and not r.is_vision
        and not r.is_engram_or_ple
        and r.group != _PREPARED_WEIGHT_GROUP
    ]
    all_non_routed_bf16 = bool(non_routed_linear) and all(r.quant_format == "BF16" for r in non_routed_linear)
    if resolved_wq == "MXFP4" and all_non_routed_bf16 and "MXFP4" in routed_fmts:
        return "MXFP4 (Routed-Only, Attn/Shared BF16)"
    if resolved_wq == "W4A16":
        return "W4A16 (Routed INT4 Group-32, Activations BF16)"
    if resolved_wq == "W4A8":
        return "W4A8 (Routed INT4, Linear W8A8)"
    if resolved_wq == "MXFP8":
        return "MXFP8 (FP8 E4M3 + E8M0/32)"
    return resolved_wq


def _append_prepared_weight_entries(
    grouped: dict[tuple[Any, ...], dict[str, Any]],
    order: list[tuple[Any, ...]],
    mem: Memory,
    prepared_weights: Sequence[PreparedWeightSpec],
    pp: int,
) -> None:
    """Append deduplicated persistent ``PreparedWeightSpec`` entries into weight table."""
    seen_backings: set[tuple[int, str]] = set()
    for spec_p in prepared_weights:
        if not isinstance(spec_p, PreparedWeightSpec):
            continue
        if spec_p.alias_of or spec_p.lifetime == "load_peak_only":
            continue
        raw_b = prepared_weight_bytes(spec_p)
        target_stages = (
            [mem.layer_stage[i] if 0 <= i < len(mem.layer_stage) else pp - 1 for i in spec_p.layer_indices]
            if spec_p.layer_indices else [pp - 1 if spec_p.scope == "draft" else 0]
        )
        st_reps = [0] * pp
        for idx, st in enumerate(target_stages):
            backing = f"{spec_p.allocation_id}:s{st}:i{idx}"
            if (st, backing) in seen_backings:
                continue
            seen_backings.add((st, backing))
            st_reps[st] += 1
        if sum(st_reps) <= 0:
            continue
        l_rows = int(spec_p.local_shape[0]) if spec_p.local_shape else 1
        l_cols = int(math.prod(spec_p.local_shape[1:])) if len(spec_p.local_shape) > 1 else 1
        fmt_p = _canonicalize_weight_quant_override(spec_p.dtype)
        key_p = (_PREPARED_WEIGHT_GROUP, spec_p.allocation_id, "prepared_weight", l_rows, l_cols, fmt_p)
        grouped[key_p] = {
            "group": _PREPARED_WEIGHT_GROUP, "name": spec_p.allocation_id,
            "category": "prepared_weight", "g_rows": l_rows, "g_cols": l_cols,
            "rule": f"prepared({spec_p.layout})", "axis": -1, "l_rows": l_rows, "l_cols": l_cols,
            "q_fmt": fmt_p, "q_rule": QUANT_RULE_FIXED_BF16,
            "is_excl": False, "q_note": spec_p.transform,
            "is_engram": False, "is_vis": False,
            "unit_p": raw_b, "unit_s": 0, "unit_a": 0, "unit_bf16": raw_b,
            "stage_reps": st_reps,
        }
        order.append(key_p)


def _finalize_weight_ledger_rows(
    grouped: Mapping[tuple[Any, ...], Mapping[str, Any]],
    order: Sequence[tuple[Any, ...]],
    mem: Memory,
    pp: int,
    *,
    peak_stage_override: int | None = None,
) -> tuple[tuple[WeightLedgerRow, ...], list[int], list[int], list[int], int]:
    """Materialize ``WeightLedgerRow`` tuples and per-stage payload/scale/engram sums."""
    peak_stage = (
        int(peak_stage_override)
        if peak_stage_override is not None and 0 <= int(peak_stage_override) < pp
        else max(range(pp), key=lambda st: float(mem.weights[st]))
    )
    stage_payload = [0] * pp
    stage_scale_aux = [0] * pp
    stage_engram_raw = [0] * pp
    rows_out: list[WeightLedgerRow] = []
    include_vit = mem.vision_accounting == "full_checkpoint"

    for key in order:
        rec = grouped[key]
        reps = tuple(int(v) for v in rec["stage_reps"])
        pk_rep = reps[peak_stage]
        p_b = int(rec["unit_p"]) * pk_rep
        s_b = int(rec["unit_s"]) * pk_rep
        a_b = int(rec["unit_a"]) * pk_rep
        rows_out.append(WeightLedgerRow(
            group=rec["group"], name=rec["name"], category=rec["category"],
            global_rows=rec["g_rows"], global_cols=rec["g_cols"],
            shard_rule=rec["rule"], shard_axis=rec["axis"],
            local_rows=rec["l_rows"], local_cols=rec["l_cols"],
            stage_repeats=reps, max_stage_repeats=max(reps, default=0),
            quant_format=rec["q_fmt"],
            payload_bytes=p_b, scale_bytes=s_b, aux_bytes=a_b,
            per_die_bytes=p_b + s_b + a_b,
            is_engram_or_ple=rec["is_engram"],
            is_quant_excluded=rec["is_excl"],
            quant_note=rec["q_note"],
            native_bf16_bytes=int(rec["unit_bf16"]) * pk_rep,
            quant_rule=rec["q_rule"],
            is_vision=rec["is_vis"],
            peak_stage_repeats=pk_rep,
        ))
        for st in range(pp):
            st_r = reps[st]
            if st_r <= 0 or (rec["is_vis"] and not include_vit):
                continue
            if rec["is_engram"]:
                stage_engram_raw[st] += (int(rec["unit_p"]) + int(rec["unit_s"]) + int(rec["unit_a"])) * st_r
                continue
            stage_payload[st] += int(rec["unit_p"]) * st_r
            stage_scale_aux[st] += (int(rec["unit_s"]) + int(rec["unit_a"])) * st_r

    for st in range(pp):
        off_tot = float(mem.expert_hbm_saved[st]) if st < len(mem.expert_hbm_saved) else 0.0
        if off_tot > 0.0:
            off_pay = float(
                mem.expert_payload_hbm_saved[st]
                if st < len(mem.expert_payload_hbm_saved) else off_tot
            )
            off_tot_i = int(round(off_tot))
            off_pay_i = min(off_tot_i, max(0, int(round(off_pay))))
            off_meta_i = max(0, off_tot_i - off_pay_i)
            stage_payload[st] = max(0, stage_payload[st] - off_pay_i)
            stage_scale_aux[st] = max(0, stage_scale_aux[st] - off_meta_i)

    return tuple(rows_out), stage_payload, stage_scale_aux, stage_engram_raw, peak_stage


def _split_mixed_quant_expert_term(
    term: WeightTerm,
    quant: QuantSpec,
) -> tuple[WeightTerm, ...]:
    """Split heterogeneous mixed-quant routed-expert banks into exact uniform-quant buckets."""
    if not term.expert_ids:
        return (term,)
    cat_head = str(term.category or "").split(".", 1)[0]
    if cat_head not in _EXPERT_CATEGORIES:
        return (term,)
    eff_quant = term.runtime_quant or term.quant or quant
    cat_quant = eff_quant.for_category(term.category)
    if not getattr(cat_quant, "expert_quant_overrides", ()):
        return (term,)
    buckets: dict[QuantSpec, list[int]] = {}
    for eid in term.expert_ids:
        ex_q = cat_quant.for_expert(int(eid))
        buckets.setdefault(ex_q, []).append(int(eid))
    if len(buckets) <= 1:
        only_q = next(iter(buckets))
        return (replace(
            term,
            quant=only_q,
            runtime_quant=(only_q if term.runtime_quant is not None else None),
        ),)
    out: list[WeightTerm] = []
    for ex_q, bucket_ids in buckets.items():
        ids_tuple = tuple(bucket_ids)
        out.append(replace(
            term,
            count=len(ids_tuple),
            resident_count=len(ids_tuple),
            expert_ids=ids_tuple,
            quant=ex_q,
            runtime_quant=(ex_q if term.runtime_quant is not None else None),
        ))
    return tuple(out)


def _collect_weight_ledger_entries(
    case: Case,
    mem: Memory,
    *,
    resolved_wq: str,
    hw_family: str,
    apply_preset_to_ignored: bool,
    prepared_weights: Sequence[PreparedWeightSpec],
) -> tuple[dict[tuple[Any, ...], dict[str, Any]], list[tuple[Any, ...]]]:
    """Collect deduplicated canonical weight terms and persistent prepared entries."""
    model = case.model
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    quant = require_model_quant(model)
    checkpoint = resolve_default_checkpoint(model.name, hw_family=hw_family)
    bottleneck_eps = tuple(getattr(mem, "bottleneck_ep_rank_by_stage", ()) or ())
    if mem.slot_plans is not None and len(bottleneck_eps) == pp and len(set(bottleneck_eps)) > 1:
        all_stage_terms = [
            stage_weight_terms(
                model, p,
                include_draft=bool(mem.draft_kind),
                draft_kind=mem.draft_kind or None,
                include_engram_tables=True,
                include_vision=True,
                layer_partition=mem.layers,
                slot_plans=mem.slot_plans,
                ep_rank=int(bottleneck_eps[st]),
                runtime=case.runtime,
            )[st]
            for st in range(pp)
        ]
    else:
        ep_rank = int(bottleneck_eps[0]) if (mem.slot_plans is not None and bottleneck_eps) else None
        all_stage_terms = stage_weight_terms(
            model, p,
            include_draft=bool(mem.draft_kind),
            draft_kind=mem.draft_kind or None,
            include_engram_tables=True,
            include_vision=True,
            layer_partition=mem.layers,
            slot_plans=mem.slot_plans,
            ep_rank=ep_rank,
            runtime=case.runtime,
        )
    shared_dp = bool(getattr(mem, "enable_shared_expert_dp", False))
    pcp_o_proj = bool(getattr(mem, "enable_pcp_o_proj_weight_sharding", False))
    dcp_q_rep = bool(getattr(mem, "dcp_q_replicate", False))
    node_ranks = int(case.machine.ranks_per_node)

    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for st in range(pp):
        for term in all_stage_terms[st]:
            if not term.runtime_owned:
                continue
            expanded = _expand_resident_terms(
                term, p, shared_dp,
                pcp_o_proj_weight_sharding=pcp_o_proj,
                dcp_q_replicate=dcp_q_rep,
                model=model,
            )
            for t_expanded, placed in expanded:
                if not t_expanded.runtime_owned:
                    continue
                for t_sub in _split_mixed_quant_expert_term(t_expanded, quant):
                    g_rows, g_cols = int(t_sub.rows), int(t_sub.cols)
                    l_rows, l_cols, l_count = _sharded_shape(t_sub, placed, node_ranks)
                    if l_count <= 0:
                        continue
                    q_fmt, q_rule, is_excl, q_note = _classify_term_format_and_rule(
                        t_sub, quant, resolved_wq, hw_family, checkpoint, apply_preset_to_ignored,
                    )
                    tot_b = int(round(term_bytes(t_sub, quant, placed, node_ranks)))
                    pay_b = int(round(term_payload_bytes(t_sub, quant, placed, node_ranks)))
                    if l_count > 1 and (tot_b % l_count != 0 or pay_b % l_count != 0):
                        rep_inc = 1
                        unit_total = tot_b
                        unit_payload = pay_b
                        unit_bf16 = l_rows * l_cols * BF16_BYTES * l_count
                    else:
                        rep_inc = int(l_count)
                        unit_total = tot_b // l_count
                        unit_payload = pay_b // l_count
                        unit_bf16 = l_rows * l_cols * BF16_BYTES
                    unit_meta = max(0, unit_total - unit_payload)
                    spec = WEIGHT_QUANT_FORMATS.get(q_fmt, WEIGHT_QUANT_FORMATS["BF16"])
                    unit_scale, unit_aux = (unit_meta, 0) if int(spec["group"]) > 0 else (0, unit_meta)
                    axis, rule_str = _resolve_shard_axis_and_rule(
                        t_sub, placed, g_rows, g_cols, l_rows, l_cols,
                    )
                    is_engram = str(t_sub.category or "").lower() in _ENGRAM_CATEGORIES
                    is_vis = _is_vision_term(t_sub)
                    key = (
                        _weight_group_label(t_sub.category, t_sub.name),
                        str(t_sub.name), str(t_sub.category),
                        g_rows, g_cols, rule_str, axis, l_rows, l_cols,
                        q_fmt, q_rule, is_engram, is_vis, unit_payload, unit_scale, unit_aux,
                    )
                    rec = grouped.get(key)
                    if rec is None:
                        rec = {
                            "group": key[0], "name": key[1], "category": key[2],
                            "g_rows": g_rows, "g_cols": g_cols, "rule": rule_str,
                            "axis": axis, "l_rows": l_rows, "l_cols": l_cols,
                            "q_fmt": q_fmt, "q_rule": q_rule,
                            "is_excl": is_excl, "q_note": q_note,
                            "is_engram": is_engram, "is_vis": is_vis,
                            "unit_p": unit_payload, "unit_s": unit_scale, "unit_a": unit_aux,
                            "unit_bf16": unit_bf16,
                            "stage_reps": [0] * pp,
                        }
                        grouped[key] = rec
                        order.append(key)
                    rec["stage_reps"][st] += rep_inc

    _append_prepared_weight_entries(grouped, order, mem, prepared_weights, pp)
    return grouped, order


def _project_cache_ledger_rows(
    case: Case,
    active_proj: CacheLedgerProjection,
    alt_projections: Mapping[str, CacheLedgerProjection],
    *,
    active_dtype: str,
    local_tokens: int,
    concurrency: int,
) -> tuple[CacheLedgerRow, ...]:
    """Project exact per-component ``CacheLedgerRow`` rows directly from ``CacheLedgerProjection``."""
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    conc = max(1, int(concurrency))
    all_projs = {active_dtype: active_proj, **alt_projections}
    legal_dtypes = tuple(all_projs.keys())

    # Union of all components present across any legal dtype & stage.
    comp_set: set[str] = set()
    for proj in all_projs.values():
        for st_map in proj.per_stage_component_batch_bytes:
            comp_set.update(st_map.keys())

    ordered_comps = [c for c in _COMPONENT_DISPLAY_ORDER if c in comp_set]
    ordered_comps.extend(sorted(comp_set.difference(ordered_comps)))

    # Select bottleneck cache stage on active projection.
    stage_totals = [sum(st_map.values()) for st_map in active_proj.per_stage_component_batch_bytes]
    peak_cache_stage = max(range(pp), key=lambda st: stage_totals[st]) if stage_totals else 0

    rows: list[CacheLedgerRow] = []
    for comp in ordered_comps:
        is_fixed_die = comp in _FIXED_PER_DIE_COMPONENTS
        scales_tok = comp not in _NON_TOKEN_SCALED_COMPONENTS
        layer_counts = active_proj.active_layers_by_component.get(comp, (0,) * pp)
        if not any(layer_counts):
            for proj in all_projs.values():
                cand = proj.active_layers_by_component.get(comp)
                if cand and any(cand):
                    layer_counts = cand
                    break
        max_layers = max(layer_counts, default=0)
        kind_label = active_proj.cache_kind_by_component.get(comp, comp)
        if kind_label == comp:
            for proj in all_projs.values():
                if comp in proj.cache_kind_by_component:
                    kind_label = proj.cache_kind_by_component[comp]
                    break

        active_batch_by_st = tuple(
            float(active_proj.per_stage_component_batch_bytes[st].get(comp, 0))
            for st in range(pp)
        )
        active_per_req_by_st = tuple(
            0.0 if is_fixed_die else float(active_proj.per_stage_component_per_req_bytes[st].get(comp, 0.0))
            for st in range(pp)
        )
        batch_b = active_batch_by_st[peak_cache_stage]
        per_req_b = 0.0 if is_fixed_die else active_per_req_by_st[peak_cache_stage]
        denom = float(max_layers * max(1, local_tokens)) if (scales_tok and max_layers > 0) else 0.0
        rate_b = (per_req_b / denom) if denom > 0.0 else 0.0

        rate_by_dt: list[tuple[str, float]] = []
        req_by_dt: list[tuple[str, float]] = []
        for dt in legal_dtypes:
            dt_proj = all_projs[dt]
            dt_batch = float(dt_proj.per_stage_component_batch_bytes[peak_cache_stage].get(comp, 0))
            if is_fixed_die:
                # Fixed per-die bytes stored directly (never divided or scaled by concurrency).
                req_by_dt.append((dt, dt_batch))
                rate_by_dt.append((dt, 0.0))
            else:
                dt_req = float(dt_proj.per_stage_component_per_req_bytes[peak_cache_stage].get(comp, 0.0))
                if dt_req == 0.0 and dt_batch > 0.0:
                    dt_req = dt_batch / float(conc)
                req_by_dt.append((dt, dt_req))
                dt_rate = (dt_req / denom) if denom > 0.0 else 0.0
                rate_by_dt.append((dt, dt_rate))

        per_stage_out = active_batch_by_st if is_fixed_die else active_per_req_by_st
        rows.append(CacheLedgerRow(
            component=comp,
            cache_kind=kind_label,
            active_layers_per_stage=tuple(int(v) for v in layer_counts),
            max_stage_layers=int(max_layers),
            bytes_per_token_per_layer=float(rate_b),
            per_request_bytes=float(per_req_b),
            batch_total_bytes=float(batch_b),
            scales_with_tokens=bool(scales_tok),
            per_stage_bytes=per_stage_out,
            bytes_per_token_by_dtype=tuple(rate_by_dt),
            per_request_bytes_by_dtype=tuple(req_by_dt),
        ))
    return tuple(rows)


def _bottleneck_die_for_stage(receipt: Any, stage: int, fallback_rank: int = 0) -> Any:
    """Select bottleneck die across all replicas and ranks for ``stage`` by headroom then peak HBM."""
    dies_list = tuple(getattr(receipt, "dies", ()) or ())
    st_dies = [d for d in dies_list if int(getattr(d, "stage", -1)) == int(stage)]
    if st_dies:
        return max(
            st_dies,
            key=lambda d: (
                -int(getattr(d, "free_hbm_headroom_bytes", 0) or 0),
                int(getattr(d, "simultaneous_peak_hbm_bytes", 0) or 0),
                int(getattr(d, "simultaneous_live_hbm_bytes", 0) or 0),
            ),
        )
    return receipt.die_receipt(0, stage, fallback_rank)


def _build_stage_budgets_from_receipt(
    case: Case,
    mem: Memory,
    proj: CacheLedgerProjection,
    *,
    stage_payload: Sequence[int],
    stage_scale_aux: Sequence[int],
    stage_engram_raw: Sequence[int],
) -> tuple[StageBudgetRow, ...]:
    """Project exact per-PP-stage ``StageBudgetRow`` with 0 B multi-key bijection to ``DieResidentReceipt``."""
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    layer_counts = stage_layer_counts(case)
    offload_engram = bool(case.runtime.engram_cpu_offload)
    budgets: list[StageBudgetRow] = []

    for st in range(pp):
        rk = proj.bottleneck_rank_by_stage[st]
        die = _bottleneck_die_for_stage(proj.receipt, st, rk)
        receipt_weight_hbm = int(
            die.checkpoint_weight_bytes + die.prepared_weight_bytes + die.vision_weight_bytes
        )
        engram_raw = int(stage_engram_raw[st])
        engram_hbm = 0 if offload_engram else engram_raw
        engram_host = int(round(mem.engram_host_dram_bytes[st])) if offload_engram else 0
        non_engram_hbm = max(0, receipt_weight_hbm - engram_hbm)
        w_scale = min(int(stage_scale_aux[st]), non_engram_hbm)
        w_payload = non_engram_hbm - w_scale
        if int(stage_payload[st]) + int(stage_scale_aux[st]) == non_engram_hbm:
            w_payload = int(stage_payload[st])
            w_scale = int(stage_scale_aux[st])
        cache_b = int(
            die.kv_cache_allocated_bytes
            + die.index_cache_allocated_bytes
            + die.recurrent_state_bytes
            + die.draft_cache_bytes
        )
        ws_b = int(die.workspace_bytes)
        total_hbm = int(die.simultaneous_peak_hbm_bytes)
        usable_b = int(die.usable_hbm_bytes)
        headroom_b = int(die.free_hbm_headroom_bytes)
        res_b = max(0, total_hbm - receipt_weight_hbm - cache_b - ws_b)
        per_req_cache = float(sum(
            v for k, v in proj.per_stage_component_per_req_bytes[st].items()
            if k not in _FIXED_PER_DIE_COMPONENTS
        ))
        budgets.append(StageBudgetRow(
            stage=st,
            owned_layers=int(layer_counts[st]),
            weight_payload_bytes=float(w_payload),
            weight_scale_aux_bytes=float(w_scale),
            engram_ple_hbm_bytes=float(engram_hbm),
            engram_ple_host_bytes=float(engram_host),
            cache_bytes=float(cache_b),
            workspace_peak_bytes=float(ws_b),
            reserve_bytes=float(res_b),
            total_hbm_bytes=float(total_hbm),
            usable_hbm_budget_bytes=float(usable_b),
            headroom_bytes=float(headroom_b),
            fits_hbm=bool(total_hbm <= usable_b),
            per_request_cache_bytes=per_req_cache,
        ))
    return tuple(budgets)


def _binary_search_concurrency(
    fits_fn: Any,
    *,
    lo: int,
    hi: int,
) -> int:
    """Exact integer binary search for max ``b`` in ``[lo, hi]`` satisfying ``fits_fn(b)``."""
    low, high = int(lo), int(hi)
    while low + 1 < high:
        mid = (low + high) // 2
        if fits_fn(mid):
            low = mid
        else:
            high = mid
    return low


def _anchored_die_headrooms(
    ref_dies: Sequence[Any],
    base_ref_by_key: Mapping[tuple[int, int, int], Any],
    base_cand_by_key: Mapping[tuple[int, int, int], Any],
) -> list[int]:
    """Project caller-anchored per-die headroom at a candidate batch using canonical receipt deltas."""
    headrooms: list[int] = []
    for d_ref in ref_dies:
        key = (int(d_ref.replica), int(d_ref.stage), int(d_ref.rank))
        b_ref = base_ref_by_key.get(key)
        b_cand = base_cand_by_key.get(key)
        if b_ref is None or b_cand is None:
            headrooms.append(int(d_ref.free_hbm_headroom_bytes))
            continue
        ref_non_ws = int(b_ref.simultaneous_peak_hbm_bytes) - int(b_ref.workspace_bytes)
        cand_non_ws = int(b_cand.simultaneous_peak_hbm_bytes) - int(b_cand.workspace_bytes)
        delta_non_ws = cand_non_ws - ref_non_ws
        d_ws = int(d_ref.workspace_bytes)
        b_ref_ws = int(b_ref.workspace_bytes)
        b_cand_ws = int(b_cand.workspace_bytes)
        if d_ws == 0 and b_ref_ws > 0:
            delta_ws = 0
        elif d_ws > b_ref_ws:
            delta_ws = max(0, b_cand_ws - d_ws)
        else:
            delta_ws = max(-d_ws, b_cand_ws - b_ref_ws)
        headrooms.append(int(d_ref.free_hbm_headroom_bytes) - delta_non_ws - delta_ws)
    return headrooms


def _compute_max_hbm_concurrency(
    case: Case,
    stage_budgets: Sequence[StageBudgetRow],
    stage_per_req_cache: Sequence[float] | None = None,
    fallback_conc: int = 0,
    *,
    phase: str = "decode",
    resolved_seq: int = 0,
    proj: CacheLedgerProjection | None = None,
    prepared_weights: Sequence[PreparedWeightSpec] = (),
    caller_anchored: bool = False,
    caller_receipt: Any = None,
) -> int:
    """Solve exact per-DP HBM concurrency via ``Memory.resident_memory_receipt``."""
    del proj
    if not stage_budgets or int(resolved_seq) <= 0:
        return 0
    seq_i = int(resolved_seq)
    phase_s = str(phase)
    mem_cache: dict[int, Memory] = {}

    def _receipt_at(cand_b: int) -> Any:
        ws_tok = resolve_ledger_workspace_tokens(
            case, phase=phase_s, resolved_seq=seq_i, resolved_conc=cand_b,
        )
        cand_mem = mem_cache.get(ws_tok)
        if cand_mem is None:
            cand_mem = Memory(case, workspace_tokens=ws_tok)
            if prepared_weights:
                cand_mem.register_prepared_weights(prepared_weights)
            if len(mem_cache) < 2:
                mem_cache[ws_tok] = cand_mem
        return cand_mem.resident_memory_receipt(
            phase=phase_s,
            sequence_tokens=seq_i,
            batch_per_dp=int(cand_b),
            vision_accounting=cand_mem.vision_accounting,
            prepared_weights=prepared_weights,
        )

    ref_dies = tuple(getattr(caller_receipt, "dies", ()) or ()) if caller_anchored and caller_receipt is not None else ()
    base_ref_by_key: dict[tuple[int, int, int], Any] = {}
    if ref_dies:
        ref_conc = max(1, int(fallback_conc))
        base_ref = _receipt_at(ref_conc)
        base_ref_by_key = {(int(d.replica), int(d.stage), int(d.rank)): d for d in base_ref.dies}

    def _headrooms(cand_b: int) -> list[int]:
        rec = _receipt_at(cand_b)
        if not ref_dies:
            return [int(d.free_hbm_headroom_bytes) for d in rec.dies]
        cand_by_key = {(int(d.replica), int(d.stage), int(d.rank)): d for d in rec.dies}
        return _anchored_die_headrooms(ref_dies, base_ref_by_key, cand_by_key)

    def _fits(cand_b: int) -> bool:
        return all(h >= 0 for h in _headrooms(cand_b))

    h1 = _headrooms(1)
    if any(h < 0 for h in h1):
        return 0
    h2 = _headrooms(2)
    if any(h < 0 for h in h2):
        return 1
    est_limits: list[int] = []
    for free1, free2 in zip(h1, h2, strict=False):
        delta = max(0, free1 - free2)
        if delta > 0:
            est_limits.append(1 + (free1 // delta))
    if not est_limits:
        # Handle slab/pool quantization where b=1->2 did not cross a slab boundary.
        per_req_vals = [
            float(stage_per_req_cache[i])
            if stage_per_req_cache is not None and i < len(stage_per_req_cache)
            else float(st.per_request_cache_bytes)
            for i, st in enumerate(stage_budgets)
        ]
        if not any(v > MIN_DENOM_EPS for v in per_req_vals):
            return 0
        lo = 2
        hi = lo * 2
        while hi < _MAX_HBM_CONCURRENCY_SEARCH_CAP and _fits(hi):
            lo = hi
            hi = min(_MAX_HBM_CONCURRENCY_SEARCH_CAP, hi * 2)
        return hi if _fits(hi) else _binary_search_concurrency(_fits, lo=lo, hi=hi)
    b_est = min(_MAX_HBM_CONCURRENCY_SEARCH_CAP, max(2, min(est_limits)))
    if _fits(b_est):
        if b_est >= _MAX_HBM_CONCURRENCY_SEARCH_CAP or not _fits(b_est + 1):
            return b_est
        lo = b_est + 1
        hi = min(_MAX_HBM_CONCURRENCY_SEARCH_CAP, lo * 2)
        while hi < _MAX_HBM_CONCURRENCY_SEARCH_CAP and _fits(hi):
            lo = hi
            hi = min(_MAX_HBM_CONCURRENCY_SEARCH_CAP, hi * 2)
        return hi if _fits(hi) else _binary_search_concurrency(_fits, lo=lo, hi=hi)
    return _binary_search_concurrency(_fits, lo=2, hi=b_est)


def _resolve_case_overrides(
    case: Case,
    *,
    hw_family: str,
    weight_quant: str | None,
    cache_dtype: str | None,
    engram_host_offload: bool | None,
    include_vision_tower: bool | None,
    apply_preset_to_ignored: bool,
) -> tuple[Case, str, str]:
    """Apply explicit ledger overrides while enforcing hardware ISA legality."""
    resolved = case
    if weight_quant is not None:
        canon_wq = _canonicalize_weight_quant_override(weight_quant)
        validate_quant_for_hardware(canon_wq, hw_family, strict=True)
        resolved = _case_with_weight_quant(
            resolved, canon_wq, apply_preset_to_ignored=apply_preset_to_ignored,
        )
    elif apply_preset_to_ignored:
        canon_wq = _normalize_quant_preset(resolved.model.quant)
        resolved = _case_with_weight_quant(
            resolved, canon_wq, apply_preset_to_ignored=True,
        )
    if cache_dtype is not None:
        canon_cd = _canonicalize_cache_dtype_override(cache_dtype)
        validate_quant_for_hardware(
            "bf16", hw_family,
            kv_cache_dtype=_CANONICAL_CACHE_TO_KV_DTYPE.get(canon_cd, "bf16"),
            strict=True,
        )
        resolved = _case_with_cache_dtype(resolved, canon_cd)
    if engram_host_offload is not None:
        resolved = replace(
            resolved,
            runtime=replace(resolved.runtime, engram_cpu_offload=bool(engram_host_offload)),
        )
    if include_vision_tower is not None:
        vis_scope = "full_checkpoint" if bool(include_vision_tower) else "text_backbone"
        rt_meta = {**dict(resolved.runtime.metadata), "vision_accounting": vis_scope}
        resolved = replace(
            resolved,
            runtime=replace(resolved.runtime, metadata=tuple(sorted(rt_meta.items()))),
        )
    resolved_wq = _normalize_quant_preset(resolved.model.quant)
    resolved_cd = _normalize_cache_dtype(resolved.model)
    validate_quant_for_hardware(
        resolved_wq, hw_family,
        kv_cache_dtype=_CANONICAL_CACHE_TO_KV_DTYPE.get(resolved_cd, "bf16"),
        strict=True,
    )
    return resolved, resolved_wq, resolved_cd


def _split_saturated_swa_gqa(
    case: Case,
    mem: Memory,
    proj: CacheLedgerProjection,
    *,
    phase: str,
    resolved_seq: int,
    resolved_conc: int,
) -> CacheLedgerProjection:
    """Split saturated sliding-window GQA layers out of ``gqa_kv`` into fixed ``window``."""
    model = case.model
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    sat_layers = [
        lp for lp in model.layer_plans
        if lp.attention == "gqa" and int(lp.window or 0) > 0 and resolved_seq >= int(lp.window or 0)
    ]
    if not sat_layers:
        return proj
    block = int(proj.normalized_block_size)
    full_counts = [0] * pp
    swa_counts = [0] * pp
    swa_req_by_st = [0.0] * pp
    hbm_ratio = float(mem.kvc_hbm_ratio)
    for lp in model.layer_plans:
        if lp.attention != "gqa":
            continue
        st = mem.layer_stage[lp.index] if lp.index < len(mem.layer_stage) else pp - 1
        if int(lp.window or 0) > 0 and resolved_seq >= int(lp.window or 0):
            swa_counts[st] += 1
            rk = proj.bottleneck_rank_by_stage[st] if (mem.rank_token_owners is not None or int(p.cp) > 1) else None
            comps = layer_cache_components(
                model, lp, p, resolved_seq, capacity_padded=True,
                interleave=block, block_size=block, rank=rk,
                owner_spans=mem.rank_token_owners if rk is not None else None,
                runtime=case.runtime, query_tokens=mem.query_tokens, phase=phase,
            )
            swa_req_by_st[st] += float(comps.get("gqa_kv", 0.0)) * hbm_ratio
        else:
            full_counts[st] += 1

    new_batch: list[dict[str, int]] = []
    new_req: list[dict[str, float]] = []
    for st in range(pp):
        b_map = dict(proj.per_stage_component_batch_bytes[st])
        r_map = dict(proj.per_stage_component_per_req_bytes[st])
        gqa_b = int(b_map.get("gqa_kv", 0))
        swa_b = min(gqa_b, int(round(swa_req_by_st[st] * resolved_conc)))
        if swa_b > 0:
            rem_b = gqa_b - swa_b
            if rem_b > 0:
                b_map["gqa_kv"] = rem_b
            else:
                b_map.pop("gqa_kv", None)
            b_map["window"] = int(b_map.get("window", 0)) + swa_b
            gqa_r = float(r_map.get("gqa_kv", 0.0))
            swa_r = min(gqa_r, swa_req_by_st[st])
            rem_r = gqa_r - swa_r
            if rem_r > MIN_DENOM_EPS:
                r_map["gqa_kv"] = rem_r
            else:
                r_map.pop("gqa_kv", None)
            r_map["window"] = float(r_map.get("window", 0.0)) + swa_r
        new_batch.append(b_map)
        new_req.append(r_map)

    layers_map = dict(proj.active_layers_by_component)
    kinds_map = dict(proj.cache_kind_by_component)
    layers_map["gqa_kv"] = tuple(full_counts)
    layers_map["window"] = tuple(swa_counts)
    kinds_map.setdefault("window", "Sliding Window KV")
    return replace(
        proj,
        per_stage_component_batch_bytes=tuple(new_batch),
        per_stage_component_per_req_bytes=tuple(new_req),
        active_layers_by_component=layers_map,
        cache_kind_by_component=kinds_map,
    )


def _split_hybrid_reserve_seq_vs_fixed(
    case: Case,
    mem: Memory,
    proj: CacheLedgerProjection,
    *,
    phase: str,
    resolved_seq: int,
    resolved_conc: int,
) -> CacheLedgerProjection:
    """Split hybrid ``page_group_reserve`` into fixed + token-scaled ``page_group_reserve_seq``."""
    if proj.hybrid_pool_receipt is None or resolved_seq <= 0:
        return proj
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    block = int(proj.normalized_block_size)
    cp_deg = max(1, int(getattr(p, "cp", 1) or 1))
    local_tok = int(math.ceil(resolved_seq / float(max(1, block * cp_deg)))) * block
    if local_tok <= 0:
        return proj
    seq_2x = 2 * local_tok * cp_deg
    use_rank = mem.rank_token_owners is not None or cp_deg > 1
    rank_probe = proj.bottleneck_rank_by_stage[0] if use_rank else None
    stages_2x, _ = mem._projected_die_cache_pools(
        seq_2x, resolved_conc, None, rank=rank_probe, phase=str(phase),
    )

    new_batch: list[dict[str, int]] = []
    new_req: list[dict[str, float]] = []
    seq_layers = [0] * pp
    for st in range(pp):
        b_map = dict(proj.per_stage_component_batch_bytes[st])
        r_map = dict(proj.per_stage_component_per_req_bytes[st])
        res_1x = int(b_map.get("page_group_reserve", 0))
        res_2x = int(stages_2x[st]["components_batch"].get("page_group_reserve", 0))
        seq_b = min(res_1x, max(0, res_2x - res_1x))
        fix_b = res_1x - seq_b
        req_1x = float(r_map.get("page_group_reserve", 0.0))
        req_2x = float(stages_2x[st]["components_per_req"].get("page_group_reserve", 0.0))
        seq_r = min(req_1x, max(0.0, req_2x - req_1x))
        fix_r = req_1x - seq_r
        if seq_b > 0:
            seq_layers[st] = 1
            b_map["page_group_reserve_seq"] = seq_b
            r_map["page_group_reserve_seq"] = seq_r
            if fix_b > 0:
                b_map["page_group_reserve"] = fix_b
                r_map["page_group_reserve"] = fix_r
            else:
                b_map.pop("page_group_reserve", None)
                r_map.pop("page_group_reserve", None)
        new_batch.append(b_map)
        new_req.append(r_map)

    if not any(seq_layers):
        return proj
    layers_map = dict(proj.active_layers_by_component)
    kinds_map = dict(proj.cache_kind_by_component)
    layers_map["page_group_reserve_seq"] = tuple(seq_layers)
    kinds_map["page_group_reserve_seq"] = "Hybrid Pool Stride Reserve (Seq-Scaled)"
    return replace(
        proj,
        per_stage_component_batch_bytes=tuple(new_batch),
        per_stage_component_per_req_bytes=tuple(new_req),
        active_layers_by_component=layers_map,
        cache_kind_by_component=kinds_map,
    )


def _refine_projection_for_ledger(
    case: Case,
    mem: Memory,
    proj: CacheLedgerProjection,
    *,
    phase: str,
    resolved_seq: int,
    resolved_conc: int,
) -> CacheLedgerProjection:
    """Refine ``CacheLedgerProjection`` for Sheet 3 seq-length scaling conservation."""
    refined = _split_saturated_swa_gqa(
        case, mem, proj, phase=phase, resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )
    return _split_hybrid_reserve_seq_vs_fixed(
        case, mem, refined, phase=phase, resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )


def _probe_legal_cache_projections(
    resolved_case: Case,
    *,
    resolved_wq: str,
    resolved_cd: str,
    hw_family: str,
    phase: str,
    resolved_seq: int,
    resolved_conc: int,
    ws_tok: int,
    prepared_weights: Sequence[PreparedWeightSpec],
) -> dict[str, CacheLedgerProjection]:
    """Project all hardware-legal alternate cache dtypes via canonical ``Memory``."""
    alt_projections: dict[str, CacheLedgerProjection] = {}
    for cand_dt in _hw_cache_dtype_candidates(resolved_case, resolved_cd):
        if cand_dt == resolved_cd:
            continue
        try:
            validate_quant_for_hardware(
                resolved_wq, hw_family,
                kv_cache_dtype=_CANONICAL_CACHE_TO_KV_DTYPE.get(cand_dt, "bf16"),
                strict=True,
            )
            alt_case = _case_with_cache_dtype(resolved_case, cand_dt)
            alt_mem = Memory(alt_case, workspace_tokens=ws_tok)
            if prepared_weights:
                alt_mem.register_prepared_weights(prepared_weights)
            raw_alt = alt_mem.cache_ledger_projection(
                scenario=str(alt_case.model.name),
                phase=str(phase),
                sequence_tokens=resolved_seq,
                batch_per_dp=resolved_conc,
                vision_accounting=alt_mem.vision_accounting,
                prepared_weights=prepared_weights,
            )
            alt_projections[cand_dt] = _refine_projection_for_ledger(
                alt_case, alt_mem, raw_alt,
                phase=str(phase), resolved_seq=resolved_seq, resolved_conc=resolved_conc,
            )
        except ModelingError:
            continue
    return alt_projections


def _component_receipt_pool(name: str) -> str:
    from mindie_agent.sim.prediction.capacity.cache import _COMPONENT_POOL_MAP

    mapped = _COMPONENT_POOL_MAP.get(name, "")
    if mapped == "indexer_k_bytes":
        return "idx"
    if mapped == "recurrent_state_bytes":
        return "rec"
    if mapped in {"draft_kv_bytes", "draft_state_bytes"}:
        return "drf"
    return "kv"


def _reconcile_stage_components_to_die(
    st_batch: Mapping[str, int],
    st_req: Mapping[str, float],
    die: Any,
    *,
    concurrency: int,
    has_mla: bool,
) -> tuple[dict[str, int], dict[str, float], dict[str, float]]:
    """Scale per-stage cache components to match ``die`` pool totals to exact 0 B."""
    conc = max(1, int(concurrency))
    targets = {
        "kv": int(die.kv_cache_allocated_bytes),
        "idx": int(die.index_cache_allocated_bytes),
        "rec": int(die.recurrent_state_bytes),
        "drf": int(die.draft_cache_bytes),
    }
    defaults = {
        "kv": "mla_kv" if has_mla else "gqa_kv",
        "idx": "index_k",
        "rec": "recurrent_state",
        "drf": "draft_kv",
    }
    new_b = {k: int(v) for k, v in st_batch.items() if int(v) > 0}
    new_r = {k: float(v) for k, v in st_req.items() if float(v) > 0.0 or k in _FIXED_PER_DIE_COMPONENTS}
    ratios: dict[str, float] = {}
    for pool_k, target_b in targets.items():
        members = [c for c in new_b if _component_receipt_pool(c) == pool_k]
        fixed_b = sum(new_b[c] for c in members if c in _FIXED_PER_DIE_COMPONENTS)
        var_members = [c for c in members if c not in _FIXED_PER_DIE_COMPONENTS]
        cur_var = sum(new_b[c] for c in var_members)
        var_target = max(0, target_b - fixed_b)
        if cur_var == var_target:
            ratios[pool_k] = 1.0
            continue
        if var_target <= 0:
            for c in var_members:
                new_b.pop(c, None)
                new_r.pop(c, None)
            ratios[pool_k] = 0.0
            continue
        if cur_var <= 0:
            cname = defaults[pool_k]
            new_b[cname] = var_target
            new_r[cname] = float(var_target) / float(conc)
            ratios[pool_k] = 1.0
            continue
        ratio = float(var_target) / float(cur_var)
        ratios[pool_k] = ratio
        running = 0
        for c in var_members:
            scaled = int(round(new_b[c] * ratio))
            new_b[c] = scaled
            new_r[c] = float(new_r.get(c, float(scaled) / float(conc))) * ratio
            running += scaled
        rem = var_target - running
        if rem != 0:
            lead = max(var_members, key=lambda c: new_b[c])
            new_b[lead] = max(0, new_b[lead] + rem)
            new_r[lead] = max(0.0, float(new_r.get(lead, 0.0)) + float(rem) / float(conc))
        for c in list(var_members):
            if new_b.get(c, 0) <= 0:
                new_b.pop(c, None)
                new_r.pop(c, None)
    return new_b, new_r, ratios


def _scale_alt_projections_by_ratios(
    alt_projections: Mapping[str, CacheLedgerProjection],
    stage_ratios: Sequence[Mapping[str, float]],
) -> dict[str, CacheLedgerProjection]:
    """Scale alternate-dtype cache projections consistently with caller-receipt ownership."""
    if all(all(abs(r - 1.0) <= MIN_DENOM_EPS for r in st_r.values()) for st_r in stage_ratios):
        return dict(alt_projections)
    scaled_out: dict[str, CacheLedgerProjection] = {}
    for dt, alt_p in alt_projections.items():
        b_list: list[dict[str, int]] = []
        r_list: list[dict[str, float]] = []
        for st, st_r in enumerate(stage_ratios):
            b_map = dict(alt_p.per_stage_component_batch_bytes[st])
            r_map = dict(alt_p.per_stage_component_per_req_bytes[st])
            for c in list(b_map):
                if c in _FIXED_PER_DIE_COMPONENTS:
                    continue
                ratio = float(st_r.get(_component_receipt_pool(c), 1.0))
                b_map[c] = int(round(b_map[c] * ratio))
                if c in r_map:
                    r_map[c] = float(r_map[c]) * ratio
            b_list.append({k: v for k, v in b_map.items() if v > 0})
            r_list.append(r_map)
        scaled_out[dt] = replace(
            alt_p,
            per_stage_component_batch_bytes=tuple(b_list),
            per_stage_component_per_req_bytes=tuple(r_list),
        )
    return scaled_out


def _anchor_projection_to_caller_receipt(
    case: Case,
    proj: CacheLedgerProjection,
    alt_projections: Mapping[str, CacheLedgerProjection],
    caller_receipt: Any,
    *,
    pp: int,
    concurrency: int,
    grouped: dict[tuple[Any, ...], dict[str, Any]],
    order: list[tuple[Any, ...]],
    prepared_weights: Sequence[PreparedWeightSpec],
) -> tuple[CacheLedgerProjection, dict[str, CacheLedgerProjection], int | None]:
    """Anchor projection, cache components, and peak weight stage to ``caller_receipt``."""
    dies_list = tuple(getattr(caller_receipt, "dies", ()) or ())
    if not dies_list or not hasattr(caller_receipt, "die_receipt"):
        return proj, dict(alt_projections), None
    bottleneck_ranks: list[int] = []
    stage_weight_totals: list[int] = []
    new_batch: list[dict[str, int]] = []
    new_req: list[dict[str, float]] = []
    stage_ratios: list[dict[str, float]] = []
    has_mla = _model_has_mla(case.model)

    for st in range(pp):
        st_dies = [d for d in dies_list if int(getattr(d, "stage", -1)) == st]
        if not st_dies:
            return proj, dict(alt_projections), None
        best_die = _bottleneck_die_for_stage(caller_receipt, st)
        bottleneck_ranks.append(int(best_die.rank))
        stage_weight_totals.append(int(
            best_die.checkpoint_weight_bytes
            + best_die.prepared_weight_bytes
            + best_die.vision_weight_bytes
        ))
        b_map, r_map, ratios = _reconcile_stage_components_to_die(
            proj.per_stage_component_batch_bytes[st],
            proj.per_stage_component_per_req_bytes[st],
            best_die, concurrency=concurrency, has_mla=has_mla,
        )
        new_batch.append(b_map)
        new_req.append(r_map)
        stage_ratios.append(ratios)
        if not prepared_weights:
            for grant in getattr(best_die, "grants", ()) or ():
                gid = str(getattr(grant, "grant_id", ""))
                gbytes = int(getattr(grant, "billed_once_bytes", 0) or 0)
                if gid.startswith("prepared:") and gbytes > 0 and getattr(grant, "lifetime", "") != "load_peak_only":
                    name = gid.removeprefix("prepared:")
                    cols = max(1, gbytes // BF16_BYTES)
                    key_p = (_PREPARED_WEIGHT_GROUP, name, "prepared_weight", 1, cols, "BF16")
                    rec = grouped.get(key_p)
                    if rec is None:
                        rec = {
                            "group": _PREPARED_WEIGHT_GROUP, "name": name,
                            "category": "prepared_weight", "g_rows": 1, "g_cols": cols,
                            "rule": "prepared", "axis": -1, "l_rows": 1, "l_cols": cols,
                            "q_fmt": "BF16", "q_rule": QUANT_RULE_FIXED_BF16,
                            "is_excl": False, "q_note": "caller_receipt_prepared",
                            "is_engram": False, "is_vis": False,
                            "unit_p": gbytes, "unit_s": 0, "unit_a": 0, "unit_bf16": gbytes,
                            "stage_reps": [0] * pp,
                        }
                        grouped[key_p] = rec
                        order.append(key_p)
                    rec["stage_reps"][st] += 1

    anchored = replace(
        proj,
        receipt=caller_receipt,
        bottleneck_rank_by_stage=tuple(bottleneck_ranks),
        per_stage_component_batch_bytes=tuple(new_batch),
        per_stage_component_per_req_bytes=tuple(new_req),
    )
    peak_w = max(range(pp), key=lambda st: stage_weight_totals[st]) if stage_weight_totals else None
    scaled_alts = _scale_alt_projections_by_ratios(alt_projections, stage_ratios)
    return anchored, scaled_alts, peak_w


def compute_memory_quant_ledger(
    case: Case,
    *,
    phase: str = "decode",
    seq_len: int | None = None,
    concurrency: int | None = None,
    weight_quant: str | None = None,
    cache_dtype: str | None = None,
    engram_host_offload: bool | None = None,
    include_vision_tower: bool | None = None,
    apply_preset_to_ignored: bool = False,
    prepared_weights: Sequence[PreparedWeightSpec] = (),
    memory_receipt: Any = None,
) -> MemoryCalculatorLedger:
    """[Cohesive-Pipeline] Project canonical ``Memory`` / ``DieResidentReceipt`` into ``MemoryCalculatorLedger``."""
    hw_sku = str(getattr(case.machine, "sku", "") or getattr(case.machine, "name", ""))
    hw_family = normalize_hw_family(hw_sku or str(getattr(case.machine, "arch_family", "")))
    has_case_override = any((
        weight_quant is not None, cache_dtype is not None, engram_host_offload is not None,
        include_vision_tower is not None, bool(apply_preset_to_ignored),
    ))
    resolved_case, resolved_wq, resolved_cd = _resolve_case_overrides(
        case, hw_family=hw_family, weight_quant=weight_quant, cache_dtype=cache_dtype,
        engram_host_offload=engram_host_offload, include_vision_tower=include_vision_tower,
        apply_preset_to_ignored=apply_preset_to_ignored,
    )
    rt = resolved_case.runtime
    p = rt.parallel
    resolved_seq = int(
        seq_len if seq_len is not None else (
            max((int(r.prompt_tokens) + int(r.output_tokens) for r in resolved_case.workload.requests), default=0)
            or int(rt.max_model_len or DEFAULT_CACHE_BLOCK_SIZE)
        )
    )
    resolved_conc = max(
        _DEFAULT_CONCURRENCY,
        int(concurrency if concurrency is not None else (len(resolved_case.workload.requests) or _DEFAULT_CONCURRENCY)),
    )
    ws_tok = resolve_ledger_workspace_tokens(
        resolved_case, phase=phase, resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )
    mem = Memory(resolved_case, workspace_tokens=ws_tok)
    if prepared_weights:
        mem.register_prepared_weights(prepared_weights)
    raw_proj = mem.cache_ledger_projection(
        scenario=str(resolved_case.model.name),
        phase=str(phase),
        sequence_tokens=resolved_seq,
        batch_per_dp=resolved_conc,
        vision_accounting=mem.vision_accounting,
        prepared_weights=prepared_weights,
    )
    proj = _refine_projection_for_ledger(
        resolved_case, mem, raw_proj,
        phase=str(phase), resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )
    alt_projections = _probe_legal_cache_projections(
        resolved_case,
        resolved_wq=resolved_wq, resolved_cd=resolved_cd, hw_family=hw_family,
        phase=str(phase), resolved_seq=resolved_seq, resolved_conc=resolved_conc,
        ws_tok=ws_tok, prepared_weights=prepared_weights,
    )
    grouped, order = _collect_weight_ledger_entries(
        resolved_case, mem,
        resolved_wq=resolved_wq, hw_family=hw_family,
        apply_preset_to_ignored=apply_preset_to_ignored,
        prepared_weights=prepared_weights,
    )
    peak_w_override: int | None = None
    caller_anchored = bool(memory_receipt is not None and not has_case_override)
    if caller_anchored:
        proj, alt_projections, peak_w_override = _anchor_projection_to_caller_receipt(
            resolved_case, proj, alt_projections, memory_receipt,
            pp=int(p.pp), concurrency=resolved_conc,
            grouped=grouped, order=order, prepared_weights=prepared_weights,
        )
    weight_rows, st_payload, st_scale, st_engram, peak_w_stage = _finalize_weight_ledger_rows(
        grouped, order, mem, int(p.pp), peak_stage_override=peak_w_override,
    )
    block_size = int(proj.normalized_block_size)
    cp_deg = max(1, int(getattr(p, "cp", 1) or 1))
    local_tok = int(math.ceil(resolved_seq / float(max(1, block_size * cp_deg)))) * block_size if resolved_seq > 0 else 0
    cache_rows = _project_cache_ledger_rows(
        resolved_case, proj, alt_projections,
        active_dtype=resolved_cd, local_tokens=local_tok, concurrency=resolved_conc,
    )
    stage_budgets = _build_stage_budgets_from_receipt(
        resolved_case, mem, proj,
        stage_payload=st_payload, stage_scale_aux=st_scale, stage_engram_raw=st_engram,
    )
    die0 = _bottleneck_die_for_stage(proj.receipt, 0, proj.bottleneck_rank_by_stage[0])
    die_hbm = float(resolved_case.machine.dies[0].hbm_bytes)
    include_vit = mem.vision_accounting == "full_checkpoint"
    offload_engram = bool(rt.engram_cpu_offload)
    hbm_w_rows = [
        r for r in weight_rows
        if not (r.is_engram_or_ple and offload_engram) and not (r.is_vision and not include_vit)
    ]
    expert_offload_b = float(
        mem.expert_hbm_saved[peak_w_stage] if 0 <= peak_w_stage < len(mem.expert_hbm_saved) else 0.0
    )
    w_footprint = max(0.0, float(sum(r.per_die_bytes for r in hbm_w_rows)) - expert_offload_b)
    native_bf16_w = float(sum(r.native_bf16_bytes for r in hbm_w_rows))
    vis_w = float(sum(r.per_die_bytes for r in weight_rows if r.is_vision)) if include_vit else 0.0
    pcp_deg = max(1, int(getattr(p, "pcp", 1) or 1))
    max_conc = _compute_max_hbm_concurrency(
        resolved_case, stage_budgets, None, resolved_conc, phase=str(phase), resolved_seq=resolved_seq,
        proj=proj, prepared_weights=prepared_weights, caller_anchored=caller_anchored,
        caller_receipt=memory_receipt if caller_anchored else None,
    )
    return MemoryCalculatorLedger(
        model_name=str(resolved_case.model.name),
        hardware_sku=hw_sku,
        phase=str(phase),
        weight_quant=resolved_wq,
        cache_dtype=resolved_cd,
        engram_host_offload=offload_engram,
        dp=int(p.dp), tp=int(p.tp), ep=int(p.ep), pp=int(p.pp),
        dcp=max(1, int(getattr(p, "dcp", p.cp) or 1)), pcp=pcp_deg,
        local_tp=int(getattr(p, "o_proj_tp", 0) or getattr(p, "local_tp", 0) or p.tp),
        shared_tp=1 if bool(getattr(mem, "enable_shared_expert_dp", False)) else int(p.tp),
        total_dies=int(p.dp * p.tp * p.pp * pcp_deg),
        seq_len=resolved_seq, concurrency=resolved_conc,
        block_size=block_size, spec_tokens=max(0, int(mem.query_tokens) - 1),
        local_cache_tokens=local_tok,
        die_hbm_capacity_bytes=die_hbm,
        gpu_memory_utilization=float(rt.gpu_memory_utilization),
        usable_hbm_bytes=float(die0.usable_hbm_bytes),
        weight_rows=weight_rows,
        cache_rows=cache_rows,
        stage_budgets=stage_budgets,
        max_stage_hbm_bytes=max((sb.total_hbm_bytes for sb in stage_budgets), default=0.0),
        max_stage_host_offload_bytes=max((sb.engram_ple_host_bytes for sb in stage_budgets), default=0.0),
        fits_hbm=all(sb.fits_hbm for sb in stage_budgets),
        sim_memory_weight_bytes_by_stage=tuple(
            float(sb.weight_payload_bytes + sb.weight_scale_aux_bytes + sb.engram_ple_hbm_bytes)
            for sb in stage_budgets
        ),
        sim_memory_cache_bytes_by_stage=tuple(float(sb.cache_bytes) for sb in stage_budgets),
        weight_quant_display=_describe_quant_display(resolved_wq, weight_rows),
        quant_exclusions=tuple(sorted(set(require_model_quant(resolved_case.model).exclusions))),
        weight_footprint_per_die_bytes=w_footprint,
        per_request_cache_bytes_max_stage=max((sb.per_request_cache_bytes for sb in stage_budgets), default=0.0),
        max_hbm_concurrency_per_dp=max_conc,
        include_vision_tower=include_vit,
        apply_preset_to_ignored=bool(apply_preset_to_ignored),
        native_bf16_weight_footprint_per_die_bytes=native_bf16_w,
        vision_weight_bytes_per_die=vis_w,
        weight_compression_ratio=(native_bf16_w / w_footprint) if w_footprint > MIN_DENOM_EPS else 1.0,
        peak_weight_stage=peak_w_stage,
    )


__all__ = [
    "C8_CACHE_WIDTH_BYTES",
    "FP8_CACHE_WIDTH_BYTES",
    "GQA_STATIC_C8_CACHE_WIDTH_BYTES",
    "KV_DTYPE_SENSITIVE_COMPONENTS",
    "MXFP8_CACHE_WIDTH_BYTES",
    "_PREPARED_WEIGHT_GROUP",
    "_cache_dtype_override_ratio",
    "_normalize_cache_dtype",
    "compute_memory_quant_ledger",
    "evaluate_weight_storage_bytes",
    "stage_layer_counts",
]


def evaluate_hbm_admissibility(
    parsed_case: Case,
    *,
    phase: PhaseKind,
    seq_len: int,
    concurrency: int,
    cell_id: str = "",
    usable_host_ddr_bytes: int | None = None,
) -> tuple[HbmAdmissibilityReceipt, MemoryCalculatorLedger]:
    """Check BOTH ``runtime_peak_hbm`` AND ``load_peak_hbm`` per die plus HiSparse usable host DDR."""
    base_seq = max(1, int(seq_len))
    declared_out = (
        max((int(getattr(req, "output_tokens", 0) or 0) for req in parsed_case.workload.requests), default=0)
        if parsed_case.workload.requests else 0
    )
    resolved_seq = max(base_seq + declared_out, base_seq) if str(phase) == "decode" else base_seq
    resolved_conc = max(1, int(concurrency))
    ws_tok = resolve_ledger_workspace_tokens(
        parsed_case, phase=str(phase), resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )
    mem = Memory(parsed_case, workspace_tokens=ws_tok)
    proj = mem.cache_ledger_projection(
        scenario=str(parsed_case.model.name),
        phase=str(phase),
        sequence_tokens=resolved_seq,
        batch_per_dp=resolved_conc,
        vision_accounting=mem.vision_accounting,
    )
    ledger = compute_memory_quant_ledger(
        parsed_case,
        phase=str(phase),
        seq_len=resolved_seq,
        concurrency=resolved_conc,
        memory_receipt=proj.receipt,
    )
    dies = proj.receipt.dies
    if dies:
        usable_by_die = tuple(max(1, int(d.usable_hbm_bytes)) for d in dies)
        rt_peaks = tuple(int(d.simultaneous_peak_hbm_bytes) for d in dies)
        ld_peaks = tuple(int(d.load_peak_hbm_bytes) for d in dies)
        host_ddr_bytes = max(int(d.host_dram_bytes) for d in dies)
    else:
        usable_by_die = (max(1, int(ledger.usable_hbm_bytes)),)
        rt_peaks = (int(ledger.max_stage_hbm_bytes),)
        ld_peaks = (int(ledger.max_stage_hbm_bytes),)
        host_ddr_bytes = int(ledger.max_stage_host_offload_bytes)

    eff_host_cap = usable_host_ddr_bytes
    if eff_host_cap is None:
        sparse_cfg = (parsed_case.runtime.kernels.get("lowerings") or {}).get("sparse_kv_offload")
        if isinstance(sparse_cfg, Mapping):
            opts = sparse_cfg.get("options") if isinstance(sparse_cfg.get("options"), Mapping) else {}
            dram_gb = opts.get("dram_size_per_dp_gb")
            if isinstance(dram_gb, (int, float)) and not isinstance(dram_gb, bool) and dram_gb > 0:
                offload_layers = [
                    lp for lp in (parsed_case.model.layer_plans or ())
                    if bool(getattr(lp, "indexer", False)) or int(getattr(lp, "index_topk", 0) or 0) > 0
                ]
                n_off = len(offload_layers) or max(1, int(parsed_case.model.layers or 1))
                reserve_b = n_off * HOST_BUFFER_POOLS * HOST_ALIGNMENT_SLAB_BYTES
                eff_host_cap = max(0, int(float(dram_gb) * float(GIB_BYTES)) - reserve_b)

    rt_fail_caps = [u for p, u in zip(rt_peaks, usable_by_die, strict=False) if p > u]
    ld_fail_caps = [u for p, u in zip(ld_peaks, usable_by_die, strict=False) if p > u]
    rt_exceed = bool(rt_fail_caps)
    ld_exceed = bool(ld_fail_caps)
    host_exceed = eff_host_cap is not None and host_ddr_bytes > eff_host_cap

    if rt_exceed and ld_exceed:
        admissible, reason = False, "HBM_RUNTIME_AND_LOAD_PEAK_EXCEEDED"
    elif ld_exceed:
        admissible, reason = False, "HBM_LOAD_PEAK_EXCEEDED"
    elif rt_exceed:
        admissible, reason = False, "HBM_RUNTIME_PEAK_EXCEEDED"
    elif host_exceed:
        admissible, reason = False, "HOST_DDR_CAPACITY_EXCEEDED"
    else:
        admissible, reason = True, "ADMISSIBLE"

    usable_scalar = (
        max(usable_by_die) if admissible
        else min(rt_fail_caps + ld_fail_caps) if (rt_fail_caps or ld_fail_caps)
        else min(usable_by_die)
    )
    max_conc = 0 if ld_exceed or host_exceed else max(0, int(ledger.max_hbm_concurrency_per_dp))
    receipt = HbmAdmissibilityReceipt(
        admissible=admissible,
        reason=reason,
        usable_hbm_bytes_per_die=usable_scalar,
        runtime_peak_hbm_bytes_by_die=rt_peaks,
        load_peak_hbm_bytes_by_die=ld_peaks,
        host_ddr_bytes=host_ddr_bytes,
        usable_host_ddr_bytes=eff_host_cap,
        max_admissible_concurrency=max_conc,
        evaluated_concurrency=resolved_conc,
        cell_id=cell_id,
    )
    return receipt, ledger


MIB_BYTES = 1024 ** 2
HOST_ALIGNMENT_SLAB_BYTES = 2 * MIB_BYTES
GIB_BYTES = 1024 ** 3
