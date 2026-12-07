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

from mindie_agent.contracts.ir.types import Phase as PhaseKind
from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE, layer_cache_components
from mindie_agent.sim.catalog.config import entry_value, replace_declarations, sorted_declarations
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.npu_checkpoints import (
    NpuCheckpointSpec,
    classify_weight_tensor_quant,
    normalize_hw_family,
    resolve_default_checkpoint,
    validate_quant_for_hardware,
)
from mindie_agent.sim.catalog.projection_roles import ROLE_ATTENTION_OUTPUT, role_width
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.catalog.weight_terms import (
    WeightTerm,
)
from mindie_agent.sim.ir.memory_ledger import DieResidentMemoryLedger, ResidentMemoryLedger
from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.residency import resolve_ledger_workspace_tokens
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import sparse_kv_host_capacity_bytes
from mindie_agent.sim.schema.bench_matrix import HbmAdmissibilityReceipt
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import wire_integer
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
    ResidentMemoryReceipt,
    StageBudgetRow,
    WeightLedgerRow,
    _weight_format_storage_spec,
)
from mindie_agent.sim.schema.model import ModelSpec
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
_FIXED_PER_DIE_COMPONENTS = frozenset({"c8_static_channel_scale", "recurrent_snapshot"})
_NON_TOKEN_SCALED_COMPONENTS = frozenset({
    "window", "recurrent_state", "conv_state", "ple_conv_state", "replay_records",
    "state_transient", "compressor_state", "index_compressor_state",
    "index_pool_tail", "draft_state", "page_group_reserve", "page_metadata",
    "c8_static_channel_scale", "recurrent_snapshot",
})
_COMPONENT_DISPLAY_ORDER = (
    "gqa_kv", "mla_kv", "window", "compressed_kv",
    "index_k", "index_pool_tail", "compressor_state", "index_compressor_state",
    "recurrent_state", "conv_state", "ple_conv_state",
    "replay_records", "state_transient",
    "draft_kv", "draft_state",
    "dcp_dp_cohort_kv", "dcp_dp_cohort_index", "dcp_dp_cohort_draft",
    "page_group_reserve", "page_group_reserve_seq", "page_metadata",
    "c8_static_channel_scale", "recurrent_snapshot",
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
    block = quant.weight_block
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


def _normalize_cache_dtype(model: ModelSpec) -> str:
    tag = str(entry_value(model.metadata, "kv_cache_tag").value_or("")).strip().lower()
    if "mxfp8" in tag:
        return "MXFP8"
    quant_dtype = model.quant.value.kv_dtype if model.quant.present else ""
    raw = str(quant_dtype or model.kv_dtype).strip().lower()
    if not raw:
        raise ModelingError("cache_kv_dtype_required")
    return _canonicalize_cache_dtype_override(raw)


def _model_has_mla(model: ModelSpec) -> bool:
    return any(plan.attention == "mla" for plan in model.layer_plans)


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
    model: ModelSpec, target_dtype: str, *, component: str = "",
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
    part = case.runtime.pp_layer_partition.value_or(())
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
    return replace(case, model=replace(case.model, quant=Slot.of(new_q)))


def _case_with_cache_dtype(case: Case, target_dtype: str) -> Case:
    """Re-resolve full model cache ABI metadata and ``QuantSpec.kv_dtype`` for ``target_dtype``."""
    canon = _canonicalize_cache_dtype_override(target_dtype)
    kv_dt = _CANONICAL_CACHE_TO_KV_DTYPE.get(canon, "bf16")
    base_q = require_model_quant(case.model)
    new_q = replace(base_q, kv_dtype=kv_dt)
    removed_keys = {"kv_cache_tag"}
    if canon != _normalize_cache_dtype(case.model):
        # Clear pinned static row-width overrides that belong only to the original dtype.
        removed_keys.add("cache_representations")
    declarations = tuple((key, value) for key, value in case.model.metadata if key not in removed_keys)
    if canon == "MXFP8":
        declarations = replace_declarations(declarations, {"kv_cache_tag": _MXFP8_KV_TAG})
    new_model = replace(
        case.model,
        quant=Slot.of(new_q),
        kv_dtype=kv_dt,
        metadata=sorted_declarations(declarations),
    )
    return replace(case, model=new_model)


def _hw_cache_dtype_candidates(case: Case, active_dtype: str) -> tuple[str, ...]:
    hw_family = normalize_hw_family(str(case.machine.sku or case.machine.arch_family))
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
    global_rows: int,
    global_cols: int,
    local_rows: int,
    local_cols: int,
) -> tuple[int, str]:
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
    eff_quant = term.runtime_quant.value_or(term.quant.value_or(quant))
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
        if str(ckpt_cls.weight_format or "").lower() in _FLOAT16_FORMATS and raw_fmt in _FLOAT16_FORMATS:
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
        is_mx = str(eff_quant.scale_format or "").lower() == "fp8_e8m0" and eff_quant.weight_block == (1, MXFP_GROUP_SIZE)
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


def _placed_weight_rows(
    mem: Memory, stage_dies: Sequence[DieResidentMemoryLedger], peak_stage: int,
    *, resolved_wq: str, hw_family: str, apply_preset_to_ignored: bool, vision_scope: str,
) -> tuple[WeightLedgerRow, ...]:
    """Project the placed backings on the selected die of each PP stage."""
    model = mem.case.model
    quant = require_model_quant(model)
    checkpoint_slot = resolve_default_checkpoint(model.name, hw_family=hw_family)
    checkpoint = checkpoint_slot.value if checkpoint_slot.present else None
    groups: dict[WeightLedgerRow, list[int]] = {}
    pp = len(stage_dies)
    for die in stage_dies:
        placement = mem._weights_on_die(die.replica, die.stage, die.rank, include_vision=vision_scope == "full_checkpoint")
        prepared = die.weights.prepared_weight_bytes
        for weight in placement.allocations:
            term, entry = weight.term, weight.entry
            fmt, rule, excluded, note = _classify_term_format_and_rule(
                term, quant, resolved_wq, hw_family, checkpoint, apply_preset_to_ignored,
            )
            if term.quant_format.present or (mem.sharding_policy is not None
                    and mem.sharding_policy.resolve_rule(term.parameter_selector).found):
                fmt = entry.quant_format.format_id
            local_rows, local_cols = entry.physical_shape[-2:]
            count = entry.physical_shape[0] if len(entry.physical_shape) == 3 else 1
            axis, shard_rule = _resolve_shard_axis_and_rule(term, term.rows, term.cols, local_rows, local_cols)
            total = weight.hbm_bytes + weight.host_bytes
            aux = total - entry.storage_bytes - entry.scale_bytes
            row = WeightLedgerRow(
                group=_weight_group_label(term.category, term.name), name=term.name, category=term.category,
                global_rows=term.rows, global_cols=term.cols, shard_rule=shard_rule, shard_axis=axis,
                local_rows=local_rows, local_cols=local_cols, stage_repeats=(), max_stage_repeats=0,
                quant_format=fmt, payload_bytes=entry.storage_bytes, scale_bytes=entry.scale_bytes,
                aux_bytes=aux, per_die_bytes=total, is_engram_or_ple=term.category in _ENGRAM_CATEGORIES,
                is_quant_excluded=excluded, quant_note=note, native_bf16_bytes=local_rows * local_cols * count * BF16_BYTES,
                quant_rule=rule, is_vision=weight.is_vision,
                hbm_resident_bytes=weight.hbm_bytes, host_offload_bytes=weight.host_bytes,
            )
            groups.setdefault(row, [0] * pp)[die.stage] += 1
            if not term.source_owned and not weight.is_vision:
                prepared -= weight.hbm_bytes
        if prepared > 0:
            row = WeightLedgerRow(
                group=_PREPARED_WEIGHT_GROUP, name="prepared_runtime_weights", category="prepared_weight",
                global_rows=0, global_cols=0, shard_rule="prepared", shard_axis=-1, local_rows=0, local_cols=0,
                stage_repeats=(), max_stage_repeats=0, quant_format="Physical", payload_bytes=prepared,
                scale_bytes=0, aux_bytes=0, per_die_bytes=prepared, is_engram_or_ple=False,
                native_bf16_bytes=prepared, hbm_resident_bytes=prepared,
            )
            groups.setdefault(row, [0] * pp)[die.stage] += 1

    result = []
    for row, repeats in groups.items():
        count = repeats[peak_stage]
        result.append(replace(
            row, stage_repeats=tuple(repeats), max_stage_repeats=max(repeats), peak_stage_repeats=count,
            payload_bytes=row.payload_bytes * count, scale_bytes=row.scale_bytes * count,
            aux_bytes=row.aux_bytes * count, per_die_bytes=row.per_die_bytes * count,
            native_bf16_bytes=row.native_bf16_bytes * count,
            hbm_resident_bytes=row.hbm_resident_bytes * count, host_offload_bytes=row.host_offload_bytes * count,
        ))
    return tuple(result)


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
    peak_cache_stage = max(range(pp), key=stage_totals.__getitem__) if stage_totals else 0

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


def _stage_budget_rows(
    stage_dies: Sequence[DieResidentMemoryLedger], layer_counts: Sequence[int], proj: CacheLedgerProjection,
) -> tuple[StageBudgetRow, ...]:
    """Project the typed per-die ledger onto the HBM bottleneck of each stage."""
    budgets = []
    for die in stage_dies:
        weights, state = die.weights, die.state_planes
        buffers = die.persistent_buffers
        snapshots = sum(p.allocated_hbm_bytes - p.valid_hbm_bytes for p in state.planes if p.plane == "ssm_state")
        scale_aux = weights.fractal_nz_pad_bytes + weights.quant_aux_scale_bytes
        budgets.append(StageBudgetRow(
            stage=die.stage, owned_layers=layer_counts[die.stage],
            weight_payload_bytes=weights.resident_hbm_total_bytes - weights.engram_weight_hbm_bytes - scale_aux,
            weight_scale_aux_bytes=scale_aux, engram_ple_hbm_bytes=weights.engram_weight_hbm_bytes,
            engram_ple_host_bytes=weights.engram_weight_host_bytes, cache_bytes=state.total_hbm_allocated_bytes,
            workspace_peak_bytes=die.transient_workspace.peak_hbm_bytes,
            reserve_bytes=buffers.total_bytes + state.total_hbm_staging_bytes,
            total_hbm_bytes=die.total_used_bytes, usable_hbm_budget_bytes=die.usable_hbm_budget_bytes,
            headroom_bytes=die.headroom_bytes, fits_hbm=die.fits_hbm,
            per_request_cache_bytes=sum(v for k, v in proj.per_stage_component_per_req_bytes[die.stage].items()
                                        if k not in _FIXED_PER_DIE_COMPONENTS),
            comm_buffer_bytes=buffers.hccl_comm_buffer_bytes,
            allocator_fragmentation_bytes=buffers.allocator_fragmentation_bytes,
            load_peak_hbm_bytes=die.load_peak_bytes, offload_ssd_bytes=state.total_ssd_bytes,
            recurrent_snapshot_hbm_bytes=snapshots,
        ))
    return tuple(budgets)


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
        canon_wq = _normalize_quant_preset(resolved.model.quant.value if resolved.model.quant.present else None)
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
        declarations = replace_declarations(resolved.runtime.metadata, {"vision_accounting": vis_scope})
        resolved = replace(
            resolved,
            runtime=replace(resolved.runtime, metadata=sorted_declarations(declarations)),
        )
    resolved_wq = _normalize_quant_preset(resolved.model.quant.value if resolved.model.quant.present else None)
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
                interleave=block, block_size=Slot.of(block) if block is not None else EMPTY_SLOT, rank=Slot.of(rk) if rk is not None else EMPTY_SLOT,
                owner_spans=Slot.of(mem.rank_token_owners)
                if rk is not None and mem.rank_token_owners is not None else EMPTY_SLOT,
                runtime=Slot.of(case.runtime), query_tokens=Slot.of(mem.query_tokens) if mem.query_tokens is not None else EMPTY_SLOT, phase=phase,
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
    if not proj.uses_hybrid_pool or resolved_seq <= 0:
        return proj
    p = case.runtime.parallel
    pp = max(1, int(p.pp))
    block = int(proj.normalized_block_size)
    cp_deg = max(1, int(p.cp or 1))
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
    """Project alternate cache dtypes that fit the case's fixed page geometry."""
    from mindie_agent.sim.catalog.paired_sfa import minimum_block_size
    from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals

    runtime = resolved_case.runtime
    declared_proposals = entry_value(runtime.metadata, "num_speculative_state_blocks")
    proposals = (
        wire_integer(declared_proposals.value, "num_speculative_state_blocks")
        if declared_proposals.present else resolve_speculative_proposals(runtime)
    )
    kda_axis = str(entry_value(runtime.metadata, "kda_parallel_axis").value_or(""))
    alt_projections: dict[str, CacheLedgerProjection] = {}
    for cand_dt in _hw_cache_dtype_candidates(resolved_case, resolved_cd):
        if cand_dt == resolved_cd:
            continue
        validate_quant_for_hardware(
            resolved_wq, hw_family,
            kv_cache_dtype=_CANONICAL_CACHE_TO_KV_DTYPE[cand_dt],
            strict=True,
        )
        alt_case = _case_with_cache_dtype(resolved_case, cand_dt)
        # The paired allocator overlays a recurrent checkpoint on one MLA
        # page. A narrower alternate dtype may require a larger manager block.
        if minimum_block_size(
            alt_case.model, tp=runtime.parallel.tp, pcp=runtime.parallel.pcp,
            proposals=proposals, kda_parallel_axis=kda_axis,
        ) > runtime.kv_block_size:
            continue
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
    return alt_projections


def _project_resident_cache_components(
    projection: CacheLedgerProjection, dies: Sequence[DieResidentMemoryLedger], concurrency: int,
) -> CacheLedgerProjection:
    """Report physical plane totals for a caller-supplied capacity ledger."""
    component = {"gqa_kv": "gqa_kv", "mla_latent": "mla_kv", "index_k": "index_k", "ssm_state": "recurrent_state",
                 "conv_state": "conv_state", "engram": "ple_conv_state"}
    stage_bytes = []
    per_request = []
    for die in dies:
        values = {component[plane.plane]: plane.allocated_hbm_bytes for plane in die.state_planes.planes
                  if plane.allocated_hbm_bytes}
        if draft := die.state_planes.draft_state_hbm_bytes:
            values["draft_state"] = draft
        snapshots = sum(plane.allocated_hbm_bytes - plane.valid_hbm_bytes
                        for plane in die.state_planes.planes if plane.plane == "ssm_state")
        if snapshots:
            values["recurrent_state"] -= snapshots
        request_bytes = {name: size / concurrency for name, size in values.items()}
        if snapshots:
            values["recurrent_snapshot"] = snapshots
            request_bytes["recurrent_snapshot"] = 0.0
        if scales := die.persistent_buffers.static_kv_scale_bytes:
            values["c8_static_channel_scale"] = scales
            request_bytes["c8_static_channel_scale"] = 0.0
        stage_bytes.append(values)
        per_request.append(request_bytes)
    return replace(
        projection, bottleneck_rank_by_stage=tuple(die.rank for die in dies),
        per_stage_component_batch_bytes=tuple(stage_bytes), per_stage_component_per_req_bytes=tuple(per_request),
    )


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
    memory_receipt: ResidentMemoryLedger | ResidentMemoryReceipt | MemoryCapacityReceipt | None = None,
) -> MemoryCalculatorLedger:
    """[Cohesive-Pipeline] Project canonical ``Memory`` / ``DieResidentReceipt`` into ``MemoryCalculatorLedger``."""
    hw_sku = str(case.machine.sku or case.machine.name)
    hw_family = normalize_hw_family(hw_sku or str(case.machine.arch_family))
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
    caller_ledger = None if has_case_override else memory_receipt
    if isinstance(caller_ledger, MemoryCapacityReceipt):
        caller_ledger = caller_ledger.ledger.value if caller_ledger.ledger.present else None
    if isinstance(caller_ledger, ResidentMemoryReceipt):
        vision_scope = caller_ledger.vision_accounting
        resident = mem.ledger_from_receipt(caller_ledger)
    else:
        vision_scope = mem.vision_accounting
        resident = caller_ledger if caller_ledger is not None else mem.ledger_from_receipt(proj.receipt)
    def remaining_hbm(die: DieResidentMemoryLedger) -> int:
        return die.usable_hbm_budget_bytes - max(die.total_used_bytes, die.load_peak_bytes)

    stage_dies = tuple(
        min((die for die in resident.dies if die.stage == stage), key=remaining_hbm)
        for stage in range(p.pp)
    )
    stage_weight_bytes = tuple(die.weights.resident_hbm_total_bytes for die in stage_dies)
    peak_w_stage = max(range(p.pp), key=stage_weight_bytes.__getitem__)
    weight_rows = _placed_weight_rows(
        mem, stage_dies, peak_w_stage, resolved_wq=resolved_wq, hw_family=hw_family,
        apply_preset_to_ignored=apply_preset_to_ignored, vision_scope=vision_scope,
    )
    block_size = proj.normalized_block_size
    local_tok = math.ceil(resolved_seq / max(1, block_size * p.cp)) * block_size if resolved_seq > 0 else 0
    if caller_ledger is not None or any(
        sum(proj.per_stage_component_batch_bytes[die.stage].values())
        != die.state_planes.total_hbm_allocated_bytes + die.persistent_buffers.static_kv_scale_bytes
        or die.rank != proj.bottleneck_rank_by_stage[die.stage] for die in stage_dies
    ):
        proj = _project_resident_cache_components(proj, stage_dies, resolved_conc)
    cache_rows = _project_cache_ledger_rows(
        resolved_case, proj, alt_projections,
        active_dtype=resolved_cd, local_tokens=local_tok, concurrency=resolved_conc,
    )
    stage_budgets = _stage_budget_rows(stage_dies, stage_layer_counts(resolved_case), proj)
    peak_weights = stage_dies[peak_w_stage].weights
    w_footprint = peak_weights.resident_hbm_total_bytes
    native_bf16_w = sum(row.native_bf16_bytes for row in weight_rows if row.hbm_resident_bytes)
    pcp_deg = p.pcp
    usable_budget = float(resident.bottleneck_die.usable_hbm_budget_bytes)
    stage_caps: list[int] = []
    for sb in stage_budgets:
        fixed_bytes = float(sb.total_hbm_bytes) - float(sb.cache_bytes)
        avail = usable_budget - fixed_bytes
        if avail < 0.0:
            stage_caps.append(0)
        elif sb.per_request_cache_bytes > MIN_DENOM_EPS:
            stage_caps.append(max(0, int(avail // float(sb.per_request_cache_bytes))))
    max_hbm_conc = min(stage_caps) if stage_caps else (resolved_conc if resident.fits_hbm else 0)
    return MemoryCalculatorLedger(
        model_name=str(resolved_case.model.name),
        hardware_sku=hw_sku,
        phase=str(phase),
        weight_quant=resolved_wq,
        cache_dtype=resolved_cd,
        engram_host_offload=resident.offload_policy.engram_cpu_offload,
        dp=int(p.dp), tp=int(p.tp), ep=int(p.ep), pp=int(p.pp),
        dcp=max(1, int(p.dcp or 1)), pcp=pcp_deg,
        local_tp=max(p.tp, role_width(ROLE_ATTENTION_OUTPUT, p)),
        shared_tp=1 if mem.enable_shared_expert_dp else int(p.tp),
        total_dies=int(p.dp * p.tp * p.pp * pcp_deg),
        seq_len=resolved_seq, concurrency=resolved_conc,
        block_size=block_size, spec_tokens=max(0, int(mem.query_tokens) - 1),
        local_cache_tokens=local_tok,
        die_hbm_capacity_bytes=resident.bottleneck_die.installed_hbm_bytes,
        gpu_memory_utilization=float(rt.gpu_memory_utilization),
        usable_hbm_bytes=resident.bottleneck_die.usable_hbm_budget_bytes,
        weight_rows=weight_rows,
        cache_rows=cache_rows,
        stage_budgets=stage_budgets,
        max_stage_hbm_bytes=max((sb.total_hbm_bytes for sb in stage_budgets), default=0.0),
        max_stage_host_offload_bytes=max(die.total_host_dram_bytes for die in resident.dies),
        fits_hbm=resident.fits_hbm,
        sim_memory_weight_bytes_by_stage=tuple(
            float(sb.weight_payload_bytes + sb.weight_scale_aux_bytes + sb.engram_ple_hbm_bytes)
            for sb in stage_budgets
        ),
        sim_memory_cache_bytes_by_stage=tuple(float(sb.cache_bytes) for sb in stage_budgets),
        weight_quant_display=_describe_quant_display(resolved_wq, weight_rows),
        quant_exclusions=tuple(sorted(set(require_model_quant(resolved_case.model).exclusions))),
        weight_footprint_per_die_bytes=w_footprint,
        per_request_cache_bytes_max_stage=max((sb.per_request_cache_bytes for sb in stage_budgets), default=0.0),
        include_vision_tower=vision_scope == "full_checkpoint",
        apply_preset_to_ignored=bool(apply_preset_to_ignored),
        native_bf16_weight_footprint_per_die_bytes=native_bf16_w,
        vision_weight_bytes_per_die=peak_weights.vision_weight_bytes,
        weight_compression_ratio=(native_bf16_w / w_footprint) if w_footprint > MIN_DENOM_EPS else 1.0,
        peak_weight_stage=peak_w_stage,
        max_hbm_concurrency_per_dp=max_hbm_conc,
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
    declared_out = max((int(req.output_tokens or 0) for req in parsed_case.workload.requests), default=0)
    resolved_seq = max(base_seq + declared_out, base_seq) if str(phase) == "decode" else base_seq
    resolved_conc = max(1, int(concurrency))
    ws_tok = resolve_ledger_workspace_tokens(
        parsed_case, phase=str(phase), resolved_seq=resolved_seq, resolved_conc=resolved_conc,
    )
    mem = Memory(parsed_case, workspace_tokens=ws_tok)
    resident = mem.ledger_from_receipt(mem.resident_memory_receipt(
        phase=str(phase), sequence_tokens=resolved_seq, batch_per_dp=resolved_conc,
    ))
    ledger = compute_memory_quant_ledger(
        parsed_case, phase=str(phase), seq_len=resolved_seq, concurrency=resolved_conc,
        memory_receipt=resident,
    )
    usable_by_die = tuple(die.usable_hbm_budget_bytes for die in resident.dies)
    rt_peaks = tuple(die.total_used_bytes for die in resident.dies)
    ld_peaks = tuple(die.load_peak_bytes for die in resident.dies)
    host_ddr_bytes = max(die.total_host_dram_bytes for die in resident.dies)

    eff_host_cap = usable_host_ddr_bytes
    if eff_host_cap is None:
        lowerings = parsed_case.runtime.kernels.get("lowerings")
        sparse_cfg = lowerings.get("sparse_kv_offload") if isinstance(lowerings, dict) else None
        if isinstance(sparse_cfg, dict):
            options = sparse_cfg.get("options")
            dram_gb = options.get("dram_size_per_dp_gb") if isinstance(options, dict) else None
            if isinstance(dram_gb, (int, float)) and not isinstance(dram_gb, bool) and dram_gb > 0:
                offload_layers = [
                    lp for lp in (parsed_case.model.layer_plans or ())
                    if lp.indexer or lp.index_topk > 0
                ]
                n_off = len(offload_layers) or max(1, int(parsed_case.model.layers or 1))
                eff_host_cap = sparse_kv_host_capacity_bytes(int(float(dram_gb) * float(GIB_BYTES)), n_off)

    rt_fail_caps = [u for p, u in zip(rt_peaks, usable_by_die, strict=True) if p > u]
    ld_fail_caps = [u for p, u in zip(ld_peaks, usable_by_die, strict=True) if p > u]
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
    receipt = HbmAdmissibilityReceipt.create(
        admissible=admissible,
        reason=reason,
        usable_hbm_bytes_per_die=usable_scalar,
        runtime_peak_hbm_bytes_by_die=rt_peaks,
        load_peak_hbm_bytes_by_die=ld_peaks,
        host_ddr_bytes=host_ddr_bytes,
        usable_host_ddr_bytes=Slot.of(eff_host_cap) if eff_host_cap is not None else EMPTY_SLOT,
        max_admissible_concurrency=ledger.max_hbm_concurrency_per_dp,
        evaluated_concurrency=resolved_conc,
        cell_id=cell_id,
    )
    return receipt, ledger


GIB_BYTES = 1024 ** 3


def strip_sparse_kv_offload_case(model: ModelSpec, runtime: Software) -> tuple[ModelSpec, Software]:
    """Restore the cache-page declaration when derived sparse offload is removed."""
    base_key = "sparse_kv_offload_base_page_groups"
    offload_key = "sparse_kv_offload"
    memory = dict(runtime.memory)
    for key, value in runtime.metadata:
        if key == base_key:
            memory["cache_page_groups"] = value
    return (
        replace(model, metadata=tuple((key, val) for key, val in model.metadata if key != offload_key)),
        replace(runtime, memory=memory, metadata=tuple(
            (key, val) for key, val in runtime.metadata if key not in {offload_key, base_key}
        )),
    )
