# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator-stack selection shared by composition, structure and serving.

[Role] Own the hardware/model-generation operator defaults that the A5 V4.1
  device adaptor, the BF16 indexer and the serving recipe inventory require,
  plus the deterministic ``operator_selection_summary`` projection.
[Invariants] Structural geometry and declared hardware capability select a
  binding; a model name, an expert weight format or a measured duration never
  does. An automatically installed default is planned by the caller's own
  program builder before installation, so a default can never reach a planner
  failure. A phase-scoped default is never installed globally.
[Timeouts & Locks] O(layers) pure construction plus one bounded planner probe.
[Side-Effect Policy] Returns metadata/lowering dictionaries; writes nothing.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format, packed_scale_type
from mindie_agent.sim.compose.bindings import (
    AUTOMATIC_LOWERINGS_KEY,
    fallback_note,
    is_automatic_lowering,
    selected_note,
    with_automatic_lowering,
)
from mindie_agent.sim.hub.abi_resolver import mqsmla_heads_supported
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandLayout, OperandPortSig
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.stack import ManifestBinding, StackTrackSpec

# --- A5 V4.1 packed cache ABI -------------------------------------------------
DECLARATION_PHASE = "declaration"
A5_ARCH = "a5"
ASCEND_BACKEND = "ascend"
BF16_ACTIVATION = "bf16"
V41_ROPE_DIM = 64
V41_HEAD_DIM = 512
V41_LATENT_MQA = "latent_mqa"
V41_CACHE_KIND = "window_compressed"
V41_COMPRESSOR = "gated_ring"
MIN_ACTIVE_DECODE_TOKENS = 1
UNIT_CONTEXT_PARALLEL = 1
MQSMLA_DEFAULT_PAGE_SIZE = 128
MQSMLA_RECIPE = "aclnn_mixed_quant_sparse_flash_mla"
MQSMLA_NATIVE = "aclnnMixedQuantSparseFlashMla"
MQSMLA_DSL_NATIVE = "tilelang_dsl.mixed_quant_sparse_flash_mla"
MQSMLA_DSL_MAX_PAGE_SIZE = 1024
KV_QUANT_BF16 = 0
KV_QUANT_FP8 = 1
KV_QUANT_MXFP8 = 2
_MQSMLA_METADATA_ELEMENTS = 2048
_MQSMLA_NATIVE_KV_GROUP_SIZE = 64
_MQSMLA_ADMITTED_STATUSES = frozenset({"admitted_shipping", "admitted_proposed_pr"})
_MQSMLA_DEFAULT_SKUS = {"A2": "ascend910b2", "A3": "ascend910_9392", "A5": "ascend950dt_9582"}
MQSMLA_FP8_WINDOW_GROUP_SIZE = 32
MQSMLA_FP4_COMPRESSED_GROUP_SIZE = 16
MQSMLA_CACHE_FORMATS = {
    "window": {"dtype": "fp8_e4m3", "group_size": MQSMLA_FP8_WINDOW_GROUP_SIZE,
               "scale_dtype": "bf16"},
    "compressed_kv": {"dtype": "fp4_e2m1", "group_size": MQSMLA_FP4_COMPRESSED_GROUP_SIZE,
                      "scale_dtype": "bf16"},
}
# The A5 V4.1 index cache is a packed 4-bit row: 64 payload bytes plus a
# uint8 scale per 32 values, i.e. 68 bytes for a 128-element index row.
INDEX_PACKED_ELEMENTS = 2
INDEX_GROUP_SIZE = 32
V41_A5_CACHE_FORMATS = {
    **MQSMLA_CACHE_FORMATS,
    "index_k": {
        "dtype": "uint8",
        "packed_elements": INDEX_PACKED_ELEMENTS,
        "group_size": INDEX_GROUP_SIZE,
        "scale_dtype": "uint8",
    },
}
V41_ROTARY_SELECTOR = "v41_rotary"
V41_ROTARY_IMPLEMENTATION = "v41_partial_rotary"
V41_ROTARY_NATIVE = "InplacePartialRotaryMul"
MQSMLA_SELECTOR = "mqsmla_attention"
PACKED_CACHE_FAMILY = "v41_packed_cache_abi"
MQSMLA_FAMILY = "mqsmla_decode"
SELECTED_REASON = "a5_mixed_quant_packed_cache_contract"
ROTARY_REASON = "a5_v41_mixed_quant_partial_rope"
CACHE_OVERRIDE_REASON = "explicit_cache_representation_override"
CP_REASON = "mqsmla_requires_context_parallel_cp1"
TP_REASON = "mqsmla_local_heads_outside_source_tp_tiling"
GROUPS_REASON = "mqsmla_output_groups_not_divisible_by_tp"
ARCH_REASON = "mqsmla_requires_a5_packed_cache_capability"
ACTIVATION_REASON = "mqsmla_requires_bf16_activation"
GEOMETRY_REASON = "mqsmla_requires_d512_rope64_single_kv_head"
CACHE_REASON_PREFIX = "mqsmla_cache_representation_contract_required:"
INT8_KV_DTYPE = "int8"
PACKED_MLA_ROPE_WIDTHS = frozenset({0, V41_ROPE_DIM})

# --- BF16 LightningIndexerV2 default and serving inventory --------------------
LIGHTNING_INDEXER_SELECTOR = "lightning_indexer"
LIGHTNING_INDEXER_FAMILY = "lightning_indexer"
LIGHTNING_INDEXER_IMPLEMENTATION = "cann_bf16_lightning_indexer_v2_complete"
BF16_INDEX_CACHE_DTYPES = frozenset({"bf16", "bfloat16"})
INDEX_PROBE_ROWS = 1


def normalize_regions(raw):
    """Comparable plain mapping for a declared cache-region contract."""
    if not isinstance(raw, Mapping):
        return None
    return {str(region): dict(declaration) if isinstance(declaration, Mapping)
            else declaration for region, declaration in raw.items()}


def structural_v41_latent_mqa(layer_plans) -> bool:
    """True for the declared V4.1 ``gated_ring`` window-compressed latent MQA.

    The leading sliding-window-only layers declare no compressor at all; every
    compressing layer must be the ``gated_ring`` variant, which is what
    distinguishes V4.1 from the ``weighted_pool`` V4 family.
    """
    plans = tuple(layer_plans or ())
    if not plans:
        return False
    if not all(
        plan.attention == "mla"
        and plan.mla_variant == V41_LATENT_MQA
        and plan.cache_kind == V41_CACHE_KIND
        and plan.head_dim == V41_HEAD_DIM
        and plan.qk_rope_head_dim == V41_ROPE_DIM
        and (not plan.compress_ratio or plan.compressor_kind == V41_COMPRESSOR)
        for plan in plans
    ):
        return False
    return any(plan.compressor_kind == V41_COMPRESSOR for plan in plans)


def is_a5_v41_packed_cache_stack(*, backend, arch, layer_plans, activation_dtype,
                                 structural_override=None) -> bool:
    """A5 capability plus the structural V4.1 contract.

    Weight quantization is deliberately absent: ``vllm_ascend/models/
    deepseek_v41/cache_config.py`` selects ``DSV41_PACKED_CACHE`` from the
    detected hardware capability, so an explicit ``quant="fp8"`` checkpoint
    uses the same packed rows as the default MXFP4-expert checkpoint.
    """
    if backend != ASCEND_BACKEND or arch != A5_ARCH or activation_dtype != BF16_ACTIVATION:
        return False
    if structural_override is not None:
        return bool(structural_override)
    return structural_v41_latent_mqa(layer_plans)


def packed_indexed_mla_cache_rope(model) -> int | None:
    """Resolve the persistent INT8 packed MLA row width, independent of phase.

    The native indexed decode kernel writes a 128-element group-scaled row, so
    a phase-only selection would let prefill and capacity use a different
    layout.  This structural resolver is the single model-preparation owner of
    that persistent format.
    """
    quant = getattr(model, "quant", None)
    if quant is None or str(getattr(quant, "kv_dtype", "")) != INT8_KV_DTYPE:
        return None
    if str(getattr(model, "activation_dtype", "")) != BF16_ACTIVATION:
        return None
    layers = [plan for plan in getattr(model, "layer_plans", ())
              if plan.attention == "mla" and int(plan.index_topk) > 0]
    if not layers:
        return None
    if any(plan.cache_kind != "dense" or plan.window or plan.noncausal_attention
           or int(plan.kv_lora_rank) != V41_HEAD_DIM
           or int(plan.qk_rope_head_dim) not in PACKED_MLA_ROPE_WIDTHS
           for plan in layers):
        return None
    widths = {int(plan.qk_rope_head_dim) for plan in layers}
    return next(iter(widths)) if len(widths) == 1 else None


def resolve_packed_indexed_mla_cache(model):
    """Install one persistent packed ``mla_kv`` representation on the model."""
    rope = packed_indexed_mla_cache_rope(model)
    if rope is None:
        return model
    from mindie_agent.sim.catalog.cache_format import with_packed_mla_cache
    return with_packed_mla_cache(model, rope)


def local_heads_supported(layer_plans, tp) -> bool:
    degree = max(int(tp), 1)
    return all(mqsmla_heads_supported(plan.num_heads // degree)
               for plan in layer_plans)


def output_groups_supported(layer_plans, tp) -> bool:
    """Grouped output projection requires ``o_groups // tp > 0`` when declared."""
    degree = max(int(tp), 1)
    return all(not int(getattr(plan, "o_groups", 0) or 0)
               or int(plan.o_groups) % degree == 0 for plan in layer_plans)


def mqsmla_decode_policy() -> dict:
    """Decode-only policy; every other geometry keeps analytical execution."""
    return {
        "cases": [{
            "domain": {
                "phases": ["decode"],
                "valid_tokens": {"min": MIN_ACTIVE_DECODE_TOKENS},
            },
            "binding": MQSMLA_RECIPE,
        }],
        "otherwise": "analytical",
    }


def automatic_mqsmla_reason(*, tp, cp, layer_plans) -> str | None:
    """Static admissibility of an automatically installed MQSMLA decode policy."""
    if int(cp) != UNIT_CONTEXT_PARALLEL:
        return CP_REASON
    if not local_heads_supported(layer_plans, tp):
        return TP_REASON
    if not output_groups_supported(layer_plans, tp):
        return GROUPS_REASON
    return None


def mqsmla_quant_mode_of(model: ModelSpec, head_dim: int) -> int | None:
    """Resolve the declared mixed-quant cache mode across both cache regions."""
    del head_dim  # Retain the argument used by the body default selector.
    window = cache_format(model, "window")
    compressed = cache_format(model, "compressed_kv")
    scale = packed_scale_type(window, compressed)
    if scale is not None:
        return KV_QUANT_FP8 if scale == "bf16" else KV_QUANT_MXFP8
    if window == compressed == CacheFormat("bf16"):
        return KV_QUANT_BF16
    return None


def packed_cache_reason(model) -> str | None:
    """First declared cache region that is not the A5 packed V4.1 ABI."""
    if mqsmla_quant_mode_of(model, V41_HEAD_DIM) in {KV_QUANT_FP8, KV_QUANT_MXFP8}:
        return None
    for region, declaration in MQSMLA_CACHE_FORMATS.items():
        if cache_format(model, region) != CacheFormat(**declaration):
            return CACHE_REASON_PREFIX + region
    return None


def _mqsmla_manifest_binding(item: ManifestBinding | Mapping) -> ManifestBinding | None:
    if isinstance(item, ManifestBinding):
        return item
    if not isinstance(item, Mapping):
        return None
    mechanism = str(item.get("mechanism_id") or "").strip()
    state = str(item.get("state") or "unmerged_pr").strip()
    ref = str(item.get("ref") or "").strip()
    if not mechanism or state not in {"merged", "unmerged_pr"} or not ref:
        return None
    source = item.get("provenance")
    provenance = source if isinstance(source, Mapping) else {}
    raw_options = item.get("options") or ()
    options = raw_options.items() if isinstance(raw_options, Mapping) else raw_options
    return ManifestBinding(
        mechanism_id=mechanism,
        state=state,
        ref=ref,
        lowering_pass_id=str(item.get("lowering_pass_id") or ""),
        provenance=SourceRef(*(str(provenance.get(key) or "") for key in (
            "repository", "revision", "relative_path", "source_sha256",
        ))),
        archs=tuple(map(str, item.get("archs") or ())),
        models=tuple(map(str, item.get("models") or ())),
        options=tuple((str(key), value) for key, value in options),
        capability_predicates=tuple(map(str, item.get("capability_predicates") or ())),
        phase_scope=tuple(map(str, item.get("phase_scope") or ())),
        notes=str(item.get("notes") or ""),
    )


def mqsmla_resolve_abi_options(runtime_metadata, *, arch=None, sku_id=None):
    metadata = dict(runtime_metadata or ())
    soc = str(metadata.get("soc_arch") or metadata.get("arch_family") or arch or "A5").strip().upper()
    sku = str(metadata.get("sku_id") or sku_id or "").strip().lower() or None
    track_spec: StackTrackSpec | None = metadata.get("abi_track_spec")
    report = metadata.get("feature_track_report")
    report = report if isinstance(report, Mapping) else {}
    spine = metadata.get("single_spine")
    spine = spine if isinstance(spine, Mapping) else {}
    explicit_track = (track_spec.track if track_spec else "") or metadata.get("abi_pr_track")
    track = str(explicit_track or (
        "eager" if metadata.get("raw_eager") else
        report.get("feature_track") or spine.get("stack_track") or "shipping"
    )).strip().lower()

    if raw_bindings := metadata.get("abi_manifest_bindings"):
        bindings = tuple(binding for item in raw_bindings
                         if (binding := _mqsmla_manifest_binding(item)) is not None)
    elif track_spec is not None and track_spec.active_bindings:
        bindings = tuple(track_spec.active_bindings)
    elif track in {"proposed", "target"} and report:
        active = {str(entry.get("id") or "").strip()
                  for entry in report.get("active_mechanisms") or ()
                  if isinstance(entry, Mapping)}
        bindings = tuple(binding for item in report.get("unmerged_pr_mechanisms") or ()
                         if (binding := _mqsmla_manifest_binding(item)) is not None
                         and binding.mechanism_id in active)
    else:
        bindings = ()
    return soc, sku, track, track_spec, bindings


def _abi_port(role: str, dtype: str, shape: tuple[int, ...], *,
              layout: OperandLayout = "ND", mode: str = "none",
              group: tuple[int, ...] = (), scale: str = "none") -> OperandPortSig:
    return OperandPortSig(role, dtype, layout, False, shape, mode, group, scale, ())


def _mqsmla_cache_ports(mode: int | None, page_size: int) -> tuple[OperandPortSig, OperandPortSig]:
    """Compose the paged KV signature from the declared on-device row formats."""
    fp8 = "fp8_e4m3fn"
    if mode is None:
        window = fp8, 544, "per_group_fp8", (MQSMLA_FP8_WINDOW_GROUP_SIZE,), "bf16"
        compressed = "fp4_e2m1", 320, "per_group_fp4", (MQSMLA_FP4_COMPRESSED_GROUP_SIZE,), "bf16"
    elif mode == KV_QUANT_FP8:
        window = compressed = fp8, 608, "packed_kv_608", (_MQSMLA_NATIVE_KV_GROUP_SIZE,), "bf16"
    elif mode == KV_QUANT_MXFP8:
        window = compressed = fp8, 584, "packed_kv_584", (_MQSMLA_NATIVE_KV_GROUP_SIZE,), "fp8_e8m0"
    else:
        window = compressed = "bf16", 2 * V41_HEAD_DIM, "dense", (), "none"

    def port(role, spec):
        dtype, width, quant, group, scale = spec
        return _abi_port(role, dtype, (1, page_size, 1, width), layout="PA_BBND",
                         mode=quant, group=group, scale=scale)

    return port("ori_kv", window), port("cmp_kv", compressed)


def _verify_mqsmla_decode_abi(*, soc_arch, sku_id, quant_mode, heads, compressed_cache,
                              topk, page_size, pr_track, track_spec, manifest_bindings):
    """Probe the sealed registry at the single-row geometry used for defaults."""
    original, compressed = _mqsmla_cache_ports(quant_mode, page_size)
    query_shape = (MIN_ACTIVE_DECODE_TOKENS, heads, V41_HEAD_DIM)
    ports = [_abi_port("q", "bf16", query_shape, mode="dense"), original]
    if compressed_cache:
        ports.append(compressed)
        if topk:
            ports.append(_abi_port("cmp_sparse_indices", "int32", (1, 1, topk)))
    ports.append(_abi_port("ori_block_table", "int32", (1, 1)))
    if compressed_cache:
        ports.append(_abi_port("cmp_block_table", "int32", (1, 1)))
    ports.extend((_abi_port("cu_seqlens_q", "int32", (2,)),
                  _abi_port("seqused_ori_kv", "int32", (1,))))
    if compressed_cache:
        ports.append(_abi_port("seqused_cmp_kv", "int32", (1,)))
    ports.extend((_abi_port("sinks", "fp32", (heads,), mode="dense"),
                  _abi_port("metadata", "int32", (_MQSMLA_METADATA_ELEMENTS,))))
    dsl = quant_mode is None
    registry = default_abi_registry()
    snapshot = registry.get_snapshot(soc_arch)
    key = AbiQueryKey(
        soc_arch=soc_arch, sku_id=sku_id or _MQSMLA_DEFAULT_SKUS.get(soc_arch, _MQSMLA_DEFAULT_SKUS["A5"]),
        abi_id=MQSMLA_DSL_NATIVE if dsl else MQSMLA_NATIVE,
        graph_motif="mixed_quant_sparse_flash_mla_dsl" if dsl else "mixed_quant_sparse_flash_mla",
        model_scope="target", draft_quant_mode="none", pr_track=pr_track,
        operands=tuple(ports), outputs=(_abi_port("attn_out", "bf16", query_shape, mode="dense"),),
        rank_placement="local", world_size=1, comm_group_id="none", comm_domain_width=1,
        comm_dtype="none", reduction_kind="none", activation_kind="none", activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0,
        top_k=topk, moe_expert_num=0, qk_rope_head_dim=V41_ROPE_DIM, mla_variant="latent_mla",
        sfa_dcp_active=False, pcp_size=1, kv_cache_dtype=original.dtype, has_kpool_indexer=False,
        dcp_size=1, is_act_and_mul=False, enabled_stack_passes=frozenset(),
        stack_or_cann_version=snapshot.stack_or_cann_version,
    )
    providers = frozenset({"tilelang"}) if dsl else frozenset()
    return registry.verify(
        key, track_spec=track_spec, manifest_bindings=manifest_bindings,
        installed_providers=providers,
    )


def mqsmla_abi_admission_reason(
    *, arch, tp, layer_plans, runtime_metadata=None, quant_mode=None,
    page_size=MQSMLA_DEFAULT_PAGE_SIZE, sku_id=None,
) -> str | None:
    """Verify MQSMLA ABI/track admission before installing an automatic policy."""
    plans = tuple(layer_plans or ())
    if not plans:
        return None
    soc_arch, resolved_sku, pr_track, track_spec, bindings = mqsmla_resolve_abi_options(
        runtime_metadata, arch=arch, sku_id=sku_id,
    )
    degree = max(int(tp), 1)
    heads = max(1, int(plans[0].num_heads) // degree)
    has_compressed = any(plan.compress_ratio > 0 for plan in plans)
    topk = max(0, max(plan.index_topk for plan in plans))
    eff_page_size = max(1, int(page_size or MQSMLA_DEFAULT_PAGE_SIZE))
    if quant_mode is None and eff_page_size > MQSMLA_DSL_MAX_PAGE_SIZE:
        return f"mqsmla_dsl_page_size_exceeds_limit:{eff_page_size}>{MQSMLA_DSL_MAX_PAGE_SIZE}"
    verdict = _verify_mqsmla_decode_abi(
        soc_arch=soc_arch,
        sku_id=resolved_sku,
        quant_mode=quant_mode,
        heads=heads,
        compressed_cache=has_compressed,
        topk=topk,
        page_size=eff_page_size,
        pr_track=pr_track,
        track_spec=track_spec,
        manifest_bindings=bindings,
    )
    if verdict.status not in _MQSMLA_ADMITTED_STATUSES:
        return f"mqsmla_abi_not_admitted:{verdict.status}:{verdict.rejection_reason}"
    return None


def static_mqsmla_reason(*, arch, cp, tp, layer_plans, model) -> str | None:
    """Full static preflight for a default-installed MQSMLA decode policy."""
    if str(arch).lower() != A5_ARCH:
        return ARCH_REASON
    if model.activation_dtype != BF16_ACTIVATION:
        return ACTIVATION_REASON
    if not all(plan.num_kv_heads == 1 and plan.head_dim == V41_HEAD_DIM
               and plan.qk_rope_head_dim == V41_ROPE_DIM for plan in layer_plans):
        return GEOMETRY_REASON
    reason = automatic_mqsmla_reason(tp=tp, cp=cp, layer_plans=layer_plans)
    return reason or packed_cache_reason(model)


def _effective_binding_name(entry) -> str | None:
    """Return the effective winning implementation name from a lowering entry."""
    if isinstance(entry, str):
        text = entry.strip()
        return text or None
    if isinstance(entry, Mapping):
        if "implementation" in entry and entry["implementation"] is not None:
            text = str(entry["implementation"]).strip()
            return text or None
        cases = entry.get("cases")
        if isinstance(cases, (list, tuple)) and cases:
            for item in cases:
                if isinstance(item, Mapping) and "binding" in item:
                    resolved = _effective_binding_name(item["binding"])
                    if resolved is not None:
                        return resolved
        otherwise = entry.get("otherwise")
        if otherwise is not None:
            return _effective_binding_name(otherwise)
    return None


def _winning_indexer_binding(lowerings: Mapping) -> str | None:
    for selector in ("lightning_indexer", "quant_lightning_indexer", "indexed_attention", "sharedkv_attention"):
        if selector in lowerings:
            return _effective_binding_name(lowerings[selector])
    fusion = lowerings.get("native_fusion")
    if isinstance(fusion, Mapping):
        return _effective_binding_name(fusion) or "native_fusion"
    return None


def apply_compose_v41_a5_defaults(*, model_dict, lowerings, backend, arch,
                                 layer_plans, activation_dtype, tp, cp,
                                 runtime_metadata=None, structural_v41=None):
    """Attach A5 V4.1 packed cache regions and decode bindings in place.

    Returns the selection notes. A caller-declared ``cache_representations``
    mapping is authoritative: when it differs from the A5 packed ABI the native
    mixed-quant claim is withdrawn and the analytical path is recorded.
    """
    notes: list[dict] = []
    if not is_a5_v41_packed_cache_stack(
        backend=backend, arch=arch, layer_plans=layer_plans,
        activation_dtype=activation_dtype, structural_override=structural_v41,
    ):
        return notes
    metadata = model_dict.setdefault("metadata", {})
    declared = normalize_regions(metadata.get("cache_representations"))
    override = (declared is not None
                and declared != normalize_regions(V41_A5_CACHE_FORMATS))
    if declared is None:
        metadata["cache_representations"] = deepcopy(V41_A5_CACHE_FORMATS)
    if override:
        notes.append(fallback_note(PACKED_CACHE_FAMILY, CACHE_OVERRIDE_REASON))
    if V41_ROTARY_SELECTOR in lowerings:
        eff_rotary = _effective_binding_name(lowerings[V41_ROTARY_SELECTOR])
        if eff_rotary is None or eff_rotary == "analytical":
            notes.append(fallback_note(V41_ROTARY_SELECTOR, "explicit_analytical_preserved"))
        elif eff_rotary == V41_ROTARY_IMPLEMENTATION:
            notes.append(selected_note(V41_ROTARY_SELECTOR, eff_rotary,
                                       V41_ROTARY_NATIVE, "explicit_declaration_preserved"))
        else:
            notes.append(selected_note(V41_ROTARY_SELECTOR, eff_rotary,
                                       eff_rotary, "explicit_declaration_preserved"))
    else:
        lowerings[V41_ROTARY_SELECTOR] = V41_ROTARY_IMPLEMENTATION
        notes.append(selected_note(V41_ROTARY_SELECTOR, V41_ROTARY_IMPLEMENTATION,
                                   V41_ROTARY_NATIVE, ROTARY_REASON))
    if MQSMLA_SELECTOR in lowerings:
        eff_mqsmla = _effective_binding_name(lowerings[MQSMLA_SELECTOR])
        if eff_mqsmla is None or eff_mqsmla == "analytical":
            notes.append(fallback_note(MQSMLA_FAMILY, "explicit_analytical_preserved"))
        elif eff_mqsmla == MQSMLA_RECIPE:
            notes.append(selected_note(MQSMLA_FAMILY, MQSMLA_RECIPE, MQSMLA_NATIVE,
                                       "explicit_declaration_preserved"))
        else:
            notes.append(selected_note(MQSMLA_FAMILY, eff_mqsmla, eff_mqsmla,
                                       "explicit_declaration_preserved"))
        return notes
    if override:
        notes.append(fallback_note(MQSMLA_FAMILY, CACHE_OVERRIDE_REASON))
        return notes
    reason = automatic_mqsmla_reason(tp=tp, cp=cp, layer_plans=layer_plans)
    if reason is not None:
        notes.append(fallback_note(MQSMLA_FAMILY, reason))
        return notes
    abi_reason = mqsmla_abi_admission_reason(
        arch=arch, tp=tp, layer_plans=layer_plans,
        runtime_metadata=runtime_metadata, quant_mode=None,
    )
    if abi_reason is not None:
        notes.append(fallback_note(MQSMLA_FAMILY, abi_reason))
        return notes
    lowerings[MQSMLA_SELECTOR] = mqsmla_decode_policy()
    if runtime_metadata is not None:
        runtime_metadata[AUTOMATIC_LOWERINGS_KEY] = tuple(
            with_automatic_lowering(runtime_metadata, MQSMLA_SELECTOR)
            [AUTOMATIC_LOWERINGS_KEY])
    notes.append(selected_note(MQSMLA_FAMILY, MQSMLA_RECIPE, MQSMLA_DSL_NATIVE,
                               SELECTED_REASON))
    return notes


def automatic_metadata(metadata, selector):
    """Runtime metadata declaring ``selector`` a structural default."""
    return with_automatic_lowering(metadata, selector)


def installed_automatically(metadata, selector):
    """True when a structural default, not the caller, installed ``selector``."""
    return is_automatic_lowering(metadata, selector)
