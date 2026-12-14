# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend speculative decoding, ACLGraph buckets, and RecoverSSM policies.

[Role] Own all ``vllm-ascend`` speculative decoding rules (DSpark, MTP,
  DeepSeek-MTP, Qwen3.5-MTP, EAGLE/EAGLE-3, DFlash/DFlash2, n-gram), Ascend FIA
  ``(K + 1) <= 16`` decode ceilings, ``n * (K + 1)`` ACLGraph capture-bucket
  generation preserving ``FULL_AND_PIECEWISE``, PD matching-K vs P1/DK rules,
  and ``RecoverSSM`` post-accept recurrent state commit policies.
[Invariants] Zero imports from ``mindie_sim.export`` or ``mindie_sim.compose``
  (AG010). ``FULL_AND_PIECEWISE`` is never collapsed to ``piecewise``.
  ``PostAcceptCommitSpec`` always advances ``published_version > base_version``
  and counts all native recurrent owners (e.g., 69 KDA layers on Kimi-K3.1).
  Shipping ``merged + DSpark`` enables KDA ``RecoverSSM`` consistently via
  merged PR #21549.
[Timeouts & Locks] Pure in-memory rules and dataclass construction; no I/O or
  locks.
[Side-Effect Policy] Returns fresh immutable records and plain dicts; never
  mutates caller inputs or global state.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from mindie_agent.sim.catalog.companion_drafts import (
    COMPANION_DRAFTS,
    MLA_COMPANION_PROFILES,
    CompanionDraft,
)
from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans, declared_draft_for_method
from mindie_agent.sim.catalog.draft_spec import (
    MTP_SPECULATIVE_METHOD_ALIASES,
    SUPPORTED_SPECULATIVE_METHODS,
    SpeculativeArchetype,
    SpeculativeDraftProvenance,
    SpeculativeExecutionContract,
    draft_compatible_with_spec_method,
    is_mtp_speculative_method,
    is_supported_speculative_method,
)
from mindie_agent.sim.catalog.kimi import kimi_dspark_for_checkpoint
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    encode_json,
    is_wire_null,
    parse_json,
    project_json,
    wire_integer,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    DFlashScorer,
    DraftSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import (
    CaptureBucketRule,
    CaptureFallback,
    CaptureMode,
    ManifestBinding,
    PostAcceptCommitSpec,
    StackTrack,
)
from mindie_agent.sim.schema.workload import normalize_speculative_method

from .profiles import (
    A2_A3_INT_ONLY_FAMILIES,
    _model_label,
    normalize_canonical_model,
    normalize_hw_family,
)

#: Ascend ``npu_fused_infer_attention_score`` maximum tokens per decode round.
ASCEND_FIA_MAX_DECODE_TOKENS = 16
MAX_SPECULATIVE_TOKENS = ASCEND_FIA_MAX_DECODE_TOKENS - 1
EP_WEIGHT_FILTER_MIN_EP = 8
A2_MAX_INTRA_NODE_TP = 8
A3_DUAL_DIE_NODE_RANKS = 16
A2_GDN_STRIDED_RECURRENT_MIN_VERIFY_TOKENS = 9

DEFAULT_MAX_NUM_SEQS = 64
#: Upstream vLLM-Ascend ``_get_reduced_cg_cap`` default ACLGraph capture token ceiling.
DEFAULT_MAX_CUDAGRAPH_CAPTURE_SIZE = 512
_CAPTURE_STEP_SMALL = 8
_CAPTURE_STEP_LARGE = 16
_CAPTURE_STEP_SWITCH = 256
DEFAULT_CAPTURE_BATCH_TIERS: tuple[int, ...] = (
    1,
    2,
    4,
    *range(_CAPTURE_STEP_SMALL, _CAPTURE_STEP_SWITCH, _CAPTURE_STEP_SMALL),
    *range(_CAPTURE_STEP_SWITCH, DEFAULT_MAX_CUDAGRAPH_CAPTURE_SIZE + 1, _CAPTURE_STEP_LARGE),
)
DEFAULT_PIECEWISE_TOKEN_TIERS: tuple[int, ...] = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
)
DEFAULT_PROMPT_LOOKUP_MAX = 4
DEFAULT_MTP_K = 3
DEFAULT_DSPARK_K = 5
DSPARK_MIN_K = 3
DSPARK_LONG_K = 7
EAGLE3_DEFAULT_K = 3
EAGLE3_MAX_K = 8
EAGLE_DEFAULT_K = 2
NGRAM_DEFAULT_K = 5
DFLASH_DEFAULT_K = 7
DFLASH2_DEFAULT_K = 8
DFLASH_MAX_K = 15
DEEPSEEK_V3_DEFAULT_K = 2
GLM5_MTP_MAX_K = 5
QWEN24T_DEFAULT_K = 1

DEFAULT_RECOVER_SSM_BATCHED_LAUNCHES = 1
DEFAULT_ACCEPTANCE_PREFIX = 1
WEIGHT_NZ_MODE_DISABLED = 0
WEIGHT_NZ_MODE_QUANT = 1
WEIGHT_NZ_MODE_ALL = 2
VALID_WEIGHT_NZ_MODES = frozenset({
    WEIGHT_NZ_MODE_DISABLED,
    WEIGHT_NZ_MODE_QUANT,
    WEIGHT_NZ_MODE_ALL,
})

ASCEND_V2_REJECTED_SPECULATIVE_METHODS = frozenset({"medusa"})
NONCAUSAL_BLOCK_DRAFT_METHODS = frozenset({"dspark", "dflash"})
SERIAL_DRAFT_METHODS = MTP_SPECULATIVE_METHOD_ALIASES | frozenset({
    "eagle", "eagle3", "draft_model",
})
ZERO_NEURAL_DRAFT_METHODS = frozenset({"ngram", "ngram_gpu"})
FULL_GRAPH_CUDAGRAPH_MODES = frozenset({"FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"})
MRV2_SEPARATE_ROUTINE_MODES = frozenset({"FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"})
KDA_DSPARK_ALLOWED_PD_CONNECTORS = frozenset({"MooncakeConnectorV2", "MooncakePullConnector"})
GDN_RECOVERSSM_ALLOWED_PD_CONNECTORS = KDA_DSPARK_ALLOWED_PD_CONNECTORS | frozenset({
    "MooncakeConnector",
    "MooncakeConnectorV1",
})
KIMI_RECOVERSSM_SOURCE_REF = "vllm_ascend/models/kimi_k3/recoverssm_config.py"
GDN_RECOVERSSM_SOURCE_REF = "vllm_ascend/models/qwen_gdn_recoverssm.py"
RECOVER_SSM_ELIGIBLE_FAMILIES = frozenset({"kda", "gdn"})
ALL_RECURRENT_ATTN_FAMILIES = frozenset({"kda", "gdn", "mamba", "mamba2"})

_CUDAGRAPH_MODE_MAP: dict[str, CaptureMode] = {
    "NONE": "none",
    "EAGER": "none",
    "PIECEWISE": "piecewise",
    "FULL": "full",
    "FULL_DECODE_ONLY": "decode_only_graph_capture",
    "DECODE_ONLY_GRAPH_CAPTURE": "decode_only_graph_capture",
    "FULL_AND_PIECEWISE": "full_and_piecewise",
}


@dataclass(frozen=True, slots=True)
class SpeculativeCompanion:
    """One documented speculative decoding companion or native draft head."""

    canonical_model: str
    method: str
    draft_model: str
    is_builtin: bool
    num_speculative_tokens: int
    min_speculative_tokens: int
    max_speculative_tokens: int
    draft_tp_policy: str = "auto"
    draft_kv_dtype_on_fp8_target: str = ""
    enforce_eager_draft: Slot[bool] = EMPTY_SLOT
    requires_no_prefix_caching: bool = False
    prompt_lookup_max: int = 0
    draft_sample_method: str = ""
    hw_draft_overrides: tuple[tuple[str, str], ...] = ()
    pd_matching_spec_tokens: bool = False
    is_primary: bool = True
    draft_architecture: str = ""
    draft_uses_mla: bool = False
    doc_source: str = ""
    notes: str = ""

    def draft_model_for_hw(self, hw_family: str) -> str:
        hw = normalize_hw_family(hw_family)
        for key, repo in self.hw_draft_overrides:
            if key == hw:
                return repo
        return self.draft_model

    def to_dict(self) -> JsonObject:
        return {
            "canonical_model": self.canonical_model,
            "method": self.method,
            "draft_model": self.draft_model,
            "is_builtin": self.is_builtin,
            "num_speculative_tokens": self.num_speculative_tokens,
            "min_speculative_tokens": self.min_speculative_tokens,
            "max_speculative_tokens": self.max_speculative_tokens,
            "draft_tp_policy": self.draft_tp_policy,
            "draft_kv_dtype_on_fp8_target": self.draft_kv_dtype_on_fp8_target,
            "enforce_eager_draft": self.enforce_eager_draft.value if self.enforce_eager_draft.present else JsonNull.NULL,
            "requires_no_prefix_caching": self.requires_no_prefix_caching,
            "prompt_lookup_max": self.prompt_lookup_max,
            "draft_sample_method": self.draft_sample_method,
            "hw_draft_overrides": {key: value for key, value in self.hw_draft_overrides},
            "pd_matching_spec_tokens": self.pd_matching_spec_tokens,
            "is_primary": self.is_primary,
            "doc_source": self.doc_source,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class ResolvedSpeculativeCompanion:
    """Resolved speculative decoding config tailored to target TP, KV dtype, and hardware."""

    canonical_model: str
    hw_family: str
    companion: SpeculativeCompanion
    method: str
    draft_model: str
    num_speculative_tokens: int
    draft_tensor_parallel_size: Slot[int]
    draft_kv_cache_dtype: str
    speculative_config: JsonObject
    alternatives: tuple[SpeculativeCompanion, ...]
    warnings: tuple[str, ...] = ()
    block_scorer: Slot[DFlashScorer] = EMPTY_SLOT
    draft_geometry: Slot[CompanionDraft] = EMPTY_SLOT

    @property
    def scorer_variant(self) -> str:
        return self.block_scorer.value.variant if self.block_scorer.present else ""

    @property
    def spec_method(self) -> str:
        return "dflash2" if self.method == "dflash" and self.scorer_variant == "dflash2" else self.method

    def to_dict(self) -> JsonObject:
        return {
            "canonical_model": self.canonical_model,
            "hw_family": self.hw_family,
            "method": self.method,
            "spec_method": self.spec_method,
            "scorer_variant": self.scorer_variant,
            "draft_model": self.draft_model,
            "is_builtin": self.companion.is_builtin,
            "num_speculative_tokens": self.num_speculative_tokens,
            "draft_tensor_parallel_size": self.draft_tensor_parallel_size.value if self.draft_tensor_parallel_size.present else JsonNull.NULL,
            "draft_kv_cache_dtype": self.draft_kv_cache_dtype,
            "speculative_config": dict(self.speculative_config),
            "block_scorer": self.block_scorer.value.wire_fields(project_json) if self.block_scorer.present else JsonNull.NULL,
            "alternatives": [alt.to_dict() for alt in self.alternatives],
            "warnings": list(self.warnings),
            "doc_source": self.companion.doc_source,
        }


@dataclass(frozen=True, slots=True)
class RecoverSsmPolicy:
    """Resolved vLLM-Ascend RecoverSSM recurrent state verification/commit policy."""

    enabled: bool
    kind: str
    readiness: str
    source_ref: str
    owner_count: int
    batched_kernel_launches: int
    reason: str

    def to_dict(self) -> JsonObject:
        return {
            "enabled": self.enabled,
            "kind": self.kind,
            "readiness": self.readiness,
            "source_ref": self.source_ref,
            "owner_count": self.owner_count,
            "batched_kernel_launches": self.batched_kernel_launches,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class VaServingRules:
    """Validated vLLM-Ascend serving configuration, CLI flags, and ISA/PD guidance."""

    canonical_model: str
    hw_family: str
    effective_kv_cache_dtype: str
    is_hybrid_recurrent: bool
    is_multimodal: bool
    speculative_enabled: bool
    resolved_speculative: Slot[ResolvedSpeculativeCompanion]
    speculative_config: JsonObject
    prefill_speculative_config: JsonObject
    decode_speculative_config: JsonObject
    compilation_config: JsonObject
    stack_extra_config: JsonObject
    safetensors_load_strategy: str
    enable_ep_weight_filter: bool
    mm_processor_cache_gb: Slot[int]
    cli_flags: tuple[str, ...]
    cli_command_snippet: str
    collective_guidance: str
    hw_isa_guidance: str
    rules_applied: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> JsonObject:
        return {
            "canonical_model": self.canonical_model,
            "hw_family": self.hw_family,
            "effective_kv_cache_dtype": self.effective_kv_cache_dtype,
            "is_hybrid_recurrent": self.is_hybrid_recurrent,
            "is_multimodal": self.is_multimodal,
            "speculative_enabled": self.speculative_enabled,
            "resolved_speculative": (
                self.resolved_speculative.value.to_dict() if self.resolved_speculative.present else JsonNull.NULL
            ),
            "speculative_config": dict(self.speculative_config),
            "prefill_speculative_config": dict(self.prefill_speculative_config),
            "decode_speculative_config": dict(self.decode_speculative_config),
            "compilation_config": dict(self.compilation_config),
            "additional_config": dict(self.stack_extra_config),
            "safetensors_load_strategy": self.safetensors_load_strategy,
            "enable_ep_weight_filter": self.enable_ep_weight_filter,
            "mm_processor_cache_gb": self.mm_processor_cache_gb.value if self.mm_processor_cache_gb.present else JsonNull.NULL,
            "cli_flags": list(self.cli_flags),
            "cli_command_snippet": self.cli_command_snippet,
            "collective_guidance": self.collective_guidance,
            "hw_isa_guidance": self.hw_isa_guidance,
            "rules_applied": list(self.rules_applied),
            "warnings": list(self.warnings),
        }


def _c(
    model: str, method: str, draft_model: str, k: int, *,
    is_builtin: bool = False, k_min: int = 1, k_max: int = MAX_SPECULATIVE_TOKENS,
    draft_tp_policy: str = "auto", draft_kv_on_fp8: str = "",
    enforce_eager: Slot[bool] = EMPTY_SLOT, no_prefix_cache: bool = False,
    prompt_lookup_max: int = 0, sample_method: str = "",
    hw_overrides: tuple[tuple[str, str], ...] = (),
    pd_match: bool = False, primary: bool = True, draft_arch: str = "",
    draft_uses_mla: bool = False, doc: str = "", notes: str = "",
) -> SpeculativeCompanion:
    return SpeculativeCompanion(
        canonical_model=model, method=method, draft_model=draft_model,
        is_builtin=is_builtin, num_speculative_tokens=k,
        min_speculative_tokens=k_min, max_speculative_tokens=EAGLE3_MAX_K if method == "eagle3" else k_max,
        draft_tp_policy=draft_tp_policy, draft_kv_dtype_on_fp8_target=draft_kv_on_fp8,
        enforce_eager_draft=enforce_eager, requires_no_prefix_caching=no_prefix_cache,
        prompt_lookup_max=prompt_lookup_max, draft_sample_method=sample_method,
        hw_draft_overrides=hw_overrides, pd_matching_spec_tokens=pd_match,
        is_primary=primary, draft_architecture=draft_arch,
        draft_uses_mla=draft_uses_mla, doc_source=doc, notes=notes,
    )


_DOC_SD = "user_guide/feature_guide/speculative_decoding.md"
_QWEN3_8B_EAGLE3 = "RedHatAI/Qwen3-8B-speculator.eagle3"
_QWEN35_27B_DFLASH = "z-lab/Qwen3.5-27B-DFlash"
_QWEN3_STANDALONE_DRAFT = "Qwen/Qwen3-0.6B"
_DFLASH2_ARCH = "DFlash2DraftModel"
_KIMI_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_KIMI_MLA_PREVIEW = "Inferact/Kimi-K3.1-Pro-DSpark-preview"
_KIMI_SWA_MAX_K = 7
_QWEN36_DFLASH = "rainney/AEON-DFlash-Qwen3.6-35B-A3B"
_MINIMAX_M25_EAGLE3 = "thoughtworks/MiniMax-M2.5-Eagle3"

# Published Hugging Face config.json geometry. EAGLE3's LM head uses draft_vocab_size.
_COMPANION_DRAFT_GEOMETRY = {
    **COMPANION_DRAFTS,
    _QWEN3_8B_EAGLE3.casefold(): CompanionDraft(
        "eagle3", 1, 4096, 12288, 32, 8, 128, 32000, 40960,
    ),
    _MINIMAX_M25_EAGLE3.casefold(): CompanionDraft(
        "eagle3", 1, 3072, 8192, 24, 8, 128, 32000, 196608,
        target_layers=(1, 30, 58),
    ),
    _QWEN35_27B_DFLASH.casefold(): CompanionDraft(
        "dflash", 6, 5120, 17408, 32, 8, 128, 248320, 262144,
        (1, 10, 18, 27, 35, 44, 52, 61), 4096, 16, False, full_attention_layers=(5,),
    ),
}

_BASE_SPECULATIVE_COMPANIONS: dict[str, tuple[SpeculativeCompanion, ...]] = {
    "kimi-k3.1": (
        _c("kimi-k3.1", "dspark", _KIMI_MLA_PREVIEW, DEFAULT_DSPARK_K,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_tp_policy="match_target",
           draft_kv_on_fp8="bfloat16", sample_method="greedy", pd_match=True, draft_uses_mla=True,
           doc="tutorials/models/Kimi-K3.1-Pro.md",
           notes="Kimi-K3.1-Pro DSpark MLA companion (H=96, markov_rank=512); draft TP matches target TP"),
        _c("kimi-k3.1", "dspark", _KIMI_SWA_DRAFT, DEFAULT_DSPARK_K,
           k_min=DSPARK_MIN_K, k_max=_KIMI_SWA_MAX_K, draft_tp_policy="match_target", primary=False,
           draft_kv_on_fp8="bfloat16", sample_method="greedy", pd_match=True, doc=_DOC_SD),
        _c("kimi-k3.1", "dspark", "Inferact/Kimi-K3-DSpark-Block5", DEFAULT_DSPARK_K,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_tp_policy="match_target",
           draft_kv_on_fp8="bfloat16", sample_method="greedy", pd_match=True, primary=False,
           draft_uses_mla=True,
           doc="tutorials/models/Kimi-K3.md",
           notes="950DT DSpark Block-5 alternative draft checkpoint"),
    ),
    "kimi-k3": (
        _c("kimi-k3", "dspark", "Eco-Tech/Kimi-K3-DSpark-MLA-NPU", DEFAULT_DSPARK_K,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_tp_policy="match_target",
           draft_kv_on_fp8="bfloat16", sample_method="greedy", pd_match=True, draft_uses_mla=True,
           hw_overrides=(("a3", "Eco-Tech/Kimi-K3-DSpark-MLA-NPU"), ("a5", "Eco-Tech/Kimi-K3-DSpark-MLA-NPU")),
           doc="tutorials/models/Kimi-K3.md",
           notes="DSpark MLA draft with merged RecoverSSM #21549"),
        _c("kimi-k3", "dspark", "Inferact/Kimi-K3-DSpark-Block5", DEFAULT_DSPARK_K,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_tp_policy="match_target",
           draft_kv_on_fp8="bfloat16", sample_method="greedy", pd_match=True, primary=False,
           draft_uses_mla=True,
           doc="tutorials/models/Kimi-K3.md"),
    ),
    "kimi-k2.6": (
        _c("kimi-k2.6", "eagle3", "lightseekorg/kimi-k2.6-eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target",
           doc="tutorials/models/Kimi-K2.6.md"),
        _c("kimi-k2.6", "dflash", "z-lab/Kimi-K2.5-DFlash", DFLASH_MAX_K,
           k_min=1, k_max=DFLASH_MAX_K, no_prefix_cache=True, primary=False,
           doc="tutorials/models/Kimi-K2.6.md"),
    ),
    "kimi-k2.5": (
        _c("kimi-k2.5", "eagle3", "lightseekorg/kimi-k2.6-eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target",
           doc="tutorials/models/Kimi-K2.6.md"),
        _c("kimi-k2.5", "dflash", "z-lab/Kimi-K2.5-DFlash", DFLASH_MAX_K,
           k_min=1, k_max=DFLASH_MAX_K, no_prefix_cache=True, primary=False,
           doc="tutorials/models/Kimi-K2.6.md"),
    ),
    "minimax-m3": (
        _c("minimax-m3", "eagle3", "Inferact/MiniMax-M3-EAGLE3-GQA", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target",
           draft_kv_on_fp8="bfloat16", doc="tutorials/models/MiniMax-M3.md"),
    ),
    "minimax-m3.1-flash": (
        _c("minimax-m3.1-flash", "dspark", "", DSPARK_LONG_K, is_builtin=True,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_kv_on_fp8="bfloat16",
           pd_match=True, doc="tutorials/models/MiniMax-M3.1-Flash.md",
           notes="Built-in DSpark; keep draft kv_cache_dtype=bfloat16 when target KV is fp8"),
        _c("minimax-m3.1-flash", "eagle3", "Inferact/MiniMax-M3-EAGLE3-GQA", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", primary=False,
           doc="tutorials/models/MiniMax-M3.md"),
    ),
    "qwen3-8b": (
        _c("qwen3-8b", "eagle3", _QWEN3_8B_EAGLE3, EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc="tutorials/models/Qwen3-Dense.md"),
        _c("qwen3-8b", "dflash", "z-lab/Qwen3-8B-DFlash-b16", DFLASH_DEFAULT_K,
           k_min=1, k_max=DFLASH_MAX_K, no_prefix_cache=True, primary=False, doc=_DOC_SD),
        _c("qwen3-8b", "dspark", "deepseek-ai/dspark_qwen3_8b_block7", DSPARK_LONG_K,
           k_min=1, k_max=DSPARK_LONG_K, enforce_eager=Slot.of(True), no_prefix_cache=True,
           pd_match=True, primary=False, doc=_DOC_SD),
    ),
    "qwen3-14b": (
        _c("qwen3-14b", "eagle3", "AngelSlim/Qwen3-14B_eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc="tutorials/models/Qwen3-Dense.md"),
        _c("qwen3-14b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "qwen3-32b": (
        _c("qwen3-32b", "eagle3", "AngelSlim/Qwen3-32B_eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc="tutorials/models/Qwen3-Dense.md"),
        _c("qwen3-32b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "qwen3-30b-a3b": (
        _c("qwen3-30b-a3b", "eagle3", "AngelSlim/Qwen3-a3B_eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc="tutorials/models/Qwen3-30B-A3B.md"),
        _c("qwen3-30b-a3b", "draft_model", _QWEN3_STANDALONE_DRAFT, DEFAULT_MTP_K,
           draft_tp_policy="one", enforce_eager=Slot.of(True), primary=False, doc=_DOC_SD),
        _c("qwen3-30b-a3b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "qwen3-235b-a22b": (
        _c("qwen3-235b-a22b", "eagle3", "AngelSlim/Qwen3-235B-A22B_eagle3", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc="tutorials/models/Qwen3-30B-A3B.md"),
    ),
    "qwen3.8-27b": (
        _c("qwen3.8-27b", "qwen3_5_mtp", "", DEFAULT_MTP_K, is_builtin=True,
           k_min=1, k_max=DEFAULT_DSPARK_K, pd_match=True, doc="tutorials/models/Qwen3.8-27B.md"),
        _c("qwen3.8-27b", "dflash", "z-lab/Qwen3.8-27B-DFlash2", DFLASH2_DEFAULT_K,
           k_min=1, k_max=DFLASH2_DEFAULT_K, no_prefix_cache=True, pd_match=True,
           primary=False, draft_arch="DFlash2DraftModel", doc=_DOC_SD,
           notes="DFlash2 candidate-lattice parallel drafter"),
        _c("qwen3.8-27b", "dflash", "niannianxu/Qwen3.8-27B-LiLiCorr-block8-epoch0", DFLASH_DEFAULT_K,
           k_min=1, k_max=DFLASH_DEFAULT_K, enforce_eager=Slot.of(True), no_prefix_cache=True,
           pd_match=True, primary=False, draft_arch="LiLiCorrDraftModel", doc=_DOC_SD,
           notes="LiLiCorr correlator draft; requires enforce_eager=true on Ascend"),
    ),
    "qwen3.8-2.4t-a95b": (
        _c("qwen3.8-2.4t-a95b", "qwen3_5_mtp", "", QWEN24T_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DEFAULT_MTP_K, pd_match=True, doc="tutorials/models/Qwen3.8-2.4T-A95B.md"),
    ),
    "llama-3.1-8b": (
        _c("llama-3.1-8b", "eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc=_DOC_SD),
        _c("llama-3.1-8b", "eagle", "yuhuili/EAGLE-LLaMA3.1-Instruct-8B", EAGLE_DEFAULT_K,
           k_min=1, k_max=DEFAULT_MTP_K, draft_tp_policy="match_target", primary=False, doc=_DOC_SD),
        _c("llama-3.1-8b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "llama-3.1-70b": (
        _c("llama-3.1-70b", "eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-70B", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc=_DOC_SD),
        _c("llama-3.1-70b", "eagle", "yuhuili/EAGLE-LLaMA3.1-Instruct-70B", EAGLE_DEFAULT_K,
           k_min=1, k_max=DEFAULT_MTP_K, draft_tp_policy="match_target", primary=False, doc=_DOC_SD),
        _c("llama-3.1-70b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "llama-3.3-70b": (
        _c("llama-3.3-70b", "eagle3", "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc=_DOC_SD),
        _c("llama-3.3-70b", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "llama-3": (
        _c("llama-3", "eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", EAGLE3_DEFAULT_K,
           k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target", doc=_DOC_SD),
        _c("llama-3", "eagle", "yuhuili/EAGLE-LLaMA3.1-Instruct-8B", EAGLE_DEFAULT_K,
           k_min=1, k_max=DEFAULT_MTP_K, draft_tp_policy="match_target", primary=False, doc=_DOC_SD),
        _c("llama-3", "ngram", "", NGRAM_DEFAULT_K, is_builtin=True,
           k_min=1, k_max=DFLASH_DEFAULT_K, prompt_lookup_max=DEFAULT_PROMPT_LOOKUP_MAX,
           primary=False, doc=_DOC_SD),
    ),
    "step-5-preview": (
        _c("step-5-preview", "mtp", "", DEFAULT_MTP_K, is_builtin=True,
           k_min=1, k_max=DEFAULT_MTP_K, doc="tutorials/models/Step-5-Preview.md"),
    ),
}


def _build_speculative_companions() -> dict[str, tuple[SpeculativeCompanion, ...]]:
    reg: dict[str, tuple[SpeculativeCompanion, ...]] = dict(_BASE_SPECULATIVE_COMPANIONS)
    for model_key in (
        "qwen3.8-flash-next", "qwen3.6-35b-a3b", "qwen3.6-27b", "qwen3.5-397b-a17b",
        "qwen3.5-122b-a10b", "qwen3.5-35b-a3b", "qwen3.5-27b", "qwen3.5-moe",
        "qwen3-next-80b-a3b",
    ):
        reg[model_key] = (
            _c(model_key, "qwen3_5_mtp", "", DEFAULT_MTP_K, is_builtin=True,
               k_min=1, k_max=DEFAULT_DSPARK_K, pd_match=True,
               doc="tutorials/models/Qwen3.8-Flash-Next.md"),
        )
    reg["qwen3.5-27b"] += (
        _c("qwen3.5-27b", "dflash", _QWEN35_27B_DFLASH, DFLASH_DEFAULT_K,
           k_max=DFLASH_MAX_K, no_prefix_cache=True, pd_match=True, primary=False,
           draft_arch="DFlashDraftModel", doc=_DOC_SD),
    )
    reg["qwen3.6-35b-a3b"] += (
        _c("qwen3.6-35b-a3b", "dflash", _QWEN36_DFLASH, DFLASH_DEFAULT_K, k_max=DFLASH_MAX_K,
           no_prefix_cache=True, pd_match=True, primary=False, draft_arch="DFlashDraftModel", doc=_DOC_SD),
        _c("qwen3.6-35b-a3b", "dflash", "z-lab/Qwen3.6-35B-A3B-DFlash", DFLASH_DEFAULT_K, k_max=DFLASH_MAX_K,
           no_prefix_cache=True, pd_match=True, primary=False, draft_arch="DFlashDraftModel", doc=_DOC_SD),
    )
    for model_key in ("deepseek-v4-flash-0731", "deepseek-v4-pro-0813", "deepseek-v4.1-flash", "deepseek-v4-10t"):
        reg[model_key] = (
            _c(model_key, "dspark", "", DEFAULT_DSPARK_K, is_builtin=True,
               k_min=DEFAULT_DSPARK_K, k_max=DSPARK_LONG_K, draft_kv_on_fp8="bfloat16", pd_match=True,
               doc="tutorials/models/DeepSeek-V4-Pro.md",
               notes="Built-in DSpark checkpoint; P and D must share num_speculative_tokens; "
                     "keep draft kv_cache_dtype=bfloat16 when target KV is fp8"),
            _c(model_key, "mtp", "", DEFAULT_MTP_K, is_builtin=True,
               k_min=1, k_max=DEFAULT_MTP_K, primary=False,
               doc="tutorials/models/DeepSeek-V4-Pro.md"),
        )
    for model_key in ("deepseek-v3", "deepseek-v3.1", "deepseek-v3.2", "deepseek-r1"):
        reg[model_key] = (
            _c(model_key, "deepseek_mtp", "", DEEPSEEK_V3_DEFAULT_K, is_builtin=True,
               k_min=1, k_max=DEFAULT_MTP_K, doc=_DOC_SD,
               notes="Single-layer exposed DeepSeek MTP; P=1, D=K under PD disaggregation"),
        )
    for model_key in ("glm-5.3", "glm-5.2", "glm-5.1", "glm-5"):
        reg[model_key] = (
            _c(model_key, "deepseek_mtp", "", DEFAULT_MTP_K, is_builtin=True,
               k_min=DEFAULT_MTP_K, k_max=GLM5_MTP_MAX_K, enforce_eager=Slot.of(True),
               doc="tutorials/models/GLM5.2.md"),
            _c(model_key, "dspark", "", DEFAULT_DSPARK_K, is_builtin=False,
               k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_kv_on_fp8="bfloat16",
               pd_match=True, primary=False, doc=_DOC_SD,
               notes="GLM DSpark supports Glm5DSparkForCausalLM or Qwen3DSparkModel"),
        )
    reg["glm-5.3-flash"] = (
        _c("glm-5.3-flash", "deepseek_mtp", "", GLM5_MTP_MAX_K, is_builtin=True,
           k_min=DEFAULT_MTP_K, k_max=GLM5_MTP_MAX_K, pd_match=True,
           doc="tutorials/models/GLM5.3-Flash.md",
           notes="Hybrid KDA target; P and D require matching num_speculative_tokens (opt-in --use-replayssm)"),
        _c("glm-5.3-flash", "dspark", "", DEFAULT_DSPARK_K, is_builtin=False,
           k_min=DSPARK_MIN_K, k_max=DSPARK_LONG_K, draft_kv_on_fp8="bfloat16",
           pd_match=True, primary=False, doc=_DOC_SD),
    )
    for model_key in ("minimax-m2", "minimax-m2.5", "minimax-m2.7"):
        reg[model_key] = (
            _c(model_key, "eagle3", _MINIMAX_M25_EAGLE3, EAGLE3_DEFAULT_K,
               k_min=1, k_max=EAGLE3_MAX_K, draft_tp_policy="match_target",
               doc="tutorials/models/MiniMax-M2.md"),
        )
    for model_key in ("kimi-k2", "kimi-k2-thinking"):
        reg[model_key] = (
            _c(model_key, "eagle3", "lightseekorg/kimi-k2.6-eagle3", EAGLE3_DEFAULT_K,
               k_min=1, k_max=DEFAULT_DSPARK_K, draft_tp_policy="match_target",
               doc="tutorials/models/Kimi-K2.6.md"),
        )
    return reg


SPECULATIVE_COMPANIONS: dict[str, tuple[SpeculativeCompanion, ...]] = _build_speculative_companions()


_COMPACT_COMPANION_KEY_MAP: dict[str, str] = {
    "".join(ch for ch in key.lower() if ch.isalnum()): key
    for key in SPECULATIVE_COMPANIONS
}


def _resolve_spec_model_key(model_id: str) -> str:
    norm = normalize_canonical_model(model_id)
    if norm in SPECULATIVE_COMPANIONS:
        return norm
    hyphenated = norm.replace("_", "-")
    if hyphenated in SPECULATIVE_COMPANIONS:
        return hyphenated
    compact = "".join(ch for ch in norm.lower() if ch.isalnum())
    if compact in _COMPACT_COMPANION_KEY_MAP:
        return _COMPACT_COMPANION_KEY_MAP[compact]
    return norm


def _load_catalog_model_structurally(model_or_id: ModelSpec | str) -> Slot[ModelSpec]:
    """Resolve a catalog model name into its structural ModelSpec without name heuristics."""
    if isinstance(model_or_id, ModelSpec):
        return Slot.of(model_or_id)
    raw = model_or_id.strip()
    if not raw:
        return EMPTY_SLOT
    from mindie_agent.sim.catalog.loading import ModelCatalogMiss, load_model

    for candidate in dict.fromkeys((raw, _resolve_spec_model_key(raw), normalize_canonical_model(raw)), True):
        if not candidate:
            continue
        try:
            return Slot.of(load_model(candidate))
        except ModelCatalogMiss:
            continue
    return EMPTY_SLOT


def is_hybrid_recurrent_model(model_or_id: ModelSpec | str) -> bool:
    """Return True structurally when the model declares KDA/GDN/Mamba recurrent layers."""
    entry = _load_catalog_model_structurally(model_or_id)
    if not entry.present:
        return False
    model = entry.value
    return any(
        str(plan.attention).lower() in ALL_RECURRENT_ATTN_FAMILIES
        or int(plan.recurrent_state_elements) > 0
        for plan in model.layer_plans
    )


def is_multimodal_model(model_or_id: ModelSpec | str) -> bool:
    """Return True structurally when the model carries a multimodal/vision tower."""
    entry = _load_catalog_model_structurally(model_or_id)
    if not entry.present:
        return False
    model = entry.value
    return model.vision.present or any(
        key == "vision_present" and bool(value) and not is_wire_null(value)
        for key, value in model.catalog_facts
    )


def draft_invocation_count_for_method(method: str, proposal_count: int) -> int:
    """Distinguish physical draft forward count from speculative proposal count K."""
    k = max(0, int(proposal_count))
    if k <= 0:
        return 0
    norm = str(method or "").strip().lower()
    if not norm or norm in ZERO_NEURAL_DRAFT_METHODS:
        return 0
    if norm in NONCAUSAL_BLOCK_DRAFT_METHODS or norm == "dflash2":
        return 1
    return k


@dataclass(frozen=True, slots=True)
class MtpLMHeadAllGather:
    """AllGather calls made by the target scoring and serial MTP draft heads."""

    target_passes: int
    draft_passes: int

    @property
    def total_passes(self) -> int:
        return self.target_passes + self.draft_passes


def mtp_lm_head_allgather(
    method: str, proposal_count: int, *, tp: int, vocab_tp: int = 1,
) -> Slot[MtpLMHeadAllGather]:
    """Count an independent target head even when MTP shares its weights."""
    if proposal_count <= 0 or not is_mtp_speculative_method(method):
        return EMPTY_SLOT
    sharded = tp > 1 or vocab_tp > 1
    return Slot.of(MtpLMHeadAllGather(int(sharded), proposal_count if sharded else 0))


def validate_fia_speculative_tokens(num_speculative_tokens: int) -> int:
    """Delegate strict Ascend FIA K <= 15 check to canonical L1 draft_spec validator."""
    from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens as _validate
    return _validate(num_speculative_tokens)


def validate_dcp_for_speculative(
    *,
    spec_method: str,
    draft_spec: Slot[DraftSpec],
    parallel: ParallelSpec,
    num_speculative_tokens: int,
    draft_tp: Slot[int] = EMPTY_SLOT,
    spec_draft_tp: Slot[int] = EMPTY_SLOT,
    dynamic_spec_widths: bool = False,
    use_v2_model_runner: bool = True,
    optimization_mode: Literal["simulation", "modeling"] = "simulation",
    allow_synthetic_gqa: bool = False,
) -> None:
    """Enforce verbatim VA/platform.py:2253-2321,2143 DCP/PCP validation order."""
    norm = str(spec_method or "none").strip().lower()
    if norm in ASCEND_V2_REJECTED_SPECULATIVE_METHODS:
        raise ModelingError(f"unsupported_speculative_method_on_ascend_v2:{norm}")
    if norm != "none" and not is_supported_speculative_method(norm):
        raise ModelingError(f"unsupported_speculative_method:{norm}")
    normalized = normalize_speculative_method(norm)
    canonical_method: SpeculativeArchetype | Literal["ngram_gpu", "dflash", "dflash2"] = (
        normalized.value if normalized.present else "none"
    )
    archetype: SpeculativeArchetype
    match canonical_method:
        case "ngram" | "ngram_gpu":
            archetype = "ngram"
        case "dspark" | "dflash" | "dflash2":
            archetype = "dspark"
        case _:
            archetype = canonical_method
    provenance: SpeculativeDraftProvenance
    if archetype == "none":
        provenance = "none"
    elif archetype == "ngram":
        provenance = "ngram_cpu_match"
    elif draft_spec.present and draft_spec.value.is_synthetic:
        declared = draft_spec.value.draft_provenance
        if declared != "synthetic_eagle3_gqa":
            raise ModelingError(f"speculative_contract_draft_provenance_invalid:{declared}")
        provenance = "synthetic_eagle3_gqa"
    else:
        provenance = "real_checkpoint"
    eff_k = validate_fia_speculative_tokens(num_speculative_tokens)
    contract = SpeculativeExecutionContract(
        archetype=archetype,
        spec_method=canonical_method,
        num_speculative_tokens=eff_k,
        requires_draft_spec=archetype not in {"none", "ngram"},
        draft_tp=int(draft_tp.value_or(0) or spec_draft_tp.value_or(0) or parallel.tp or 1),
        draft_dcp=1,
        neural_draft_forwards=draft_invocation_count_for_method(canonical_method, eff_k),
        requires_draft_prepare=archetype not in {"none", "ngram"},
        optimization_mode=optimization_mode,
        allow_synthetic_gqa=bool(allow_synthetic_gqa),
        draft_provenance=provenance,
    )
    contract.validate_dcp_spec_gate(
        draft_spec,
        parallel,
        dynamic_spec_widths=dynamic_spec_widths,
        use_v2_model_runner=use_v2_model_runner,
        draft_tp_override=draft_tp,
        spec_draft_tp=spec_draft_tp,
    )


def _require_int_spec_k(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"ascend_fia_speculative_tokens_invalid:{value!r}")
    return int(value)


def clamp_fia_speculative_tokens(num_speculative_tokens: int) -> tuple[int, Slot[str]]:
    """Clamp speculative token count to Ascend FIA ``(K + 1) <= 16`` ceiling."""
    requested = _require_int_spec_k(num_speculative_tokens)
    if requested < 0:
        return 0, Slot.of(f"fia_spec_tokens_negative_clamped:{requested}->0")
    if requested + 1 > ASCEND_FIA_MAX_DECODE_TOKENS:
        return (
            MAX_SPECULATIVE_TOKENS,
            Slot.of(
                f"fia_16_token_limit_clamped:{requested}->{MAX_SPECULATIVE_TOKENS}:"
                "npu_fused_infer_attention_score requires (num_speculative_tokens + 1) <= 16"
            ),
        )
    return requested, EMPTY_SLOT


def normalize_capture_mode(raw_mode: str, *, enforce_eager: bool = False) -> CaptureMode:
    """Map vLLM-Ascend cudagraph mode string to canonical L0 ``CaptureMode`` without loss."""
    if enforce_eager:
        return "none"
    if not raw_mode.strip():
        return "decode_only_graph_capture"
    text = str(raw_mode).strip().upper()
    if text not in _CUDAGRAPH_MODE_MAP:
        raise ModelingError(f"unsupported_cudagraph_mode:{raw_mode!r}")
    return _CUDAGRAPH_MODE_MAP[text]


def compute_aclgraph_capture_sizes(
    batch_sizes: Slot[Sequence[int]] = EMPTY_SLOT,
    *,
    num_speculative_tokens: int = 0,
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
    cudagraph_mode: str = "FULL_DECODE_ONLY",
) -> tuple[int, ...]:
    """Generate ACLGraph capture sizes respecting ``n * (K + 1)`` capped at 512 tokens.

    Mirrors vLLM-Ascend ``_get_reduced_cg_cap``: default capture sizes cap at
    ``min(max_num_seqs * (1 + k), 512)`` with dense step-8/step-16 tiers so
    batches above the cap run eager unpadded instead of exploding padding.
    """
    k = validate_fia_speculative_tokens(_require_int_spec_k(num_speculative_tokens))
    stride = k + 1
    limit = max(1, int(max_num_seqs))
    mode_upper = str(cudagraph_mode or "FULL_DECODE_ONLY").strip().upper()
    scale_by_stride = mode_upper in FULL_GRAPH_CUDAGRAPH_MODES and k > 0
    if batch_sizes.present:
        raw_bs = sorted({max(1, int(b)) for b in batch_sizes.value if int(b) > 0})
        if scale_by_stride:
            return tuple(sorted({b * stride for b in raw_bs}))
        return tuple(raw_bs)
    token_cap = min(limit * stride, DEFAULT_MAX_CUDAGRAPH_CAPTURE_SIZE)
    raw_tokens = [t for t in DEFAULT_CAPTURE_BATCH_TIERS if t <= token_cap]
    if token_cap not in raw_tokens:
        raw_tokens.append(token_cap)
    if scale_by_stride:
        rounded = sorted({
            sz for t in raw_tokens
            if (sz := _round_up_to_stride(t, stride)) <= token_cap
        })
        return tuple(rounded) if rounded else (stride,)
    return tuple(sorted(set(raw_tokens)))


def _round_up_to_stride(size: int, stride: int) -> int:
    return ((size + stride - 1) // stride) * stride


def validate_aclgraph_capture_sizes(
    capture_sizes: Sequence[int],
    *,
    num_speculative_tokens: int = 0,
    cudagraph_mode: str = "FULL_DECODE_ONLY",
    use_v2_model_runner: bool = True,
    max_cudagraph_capture_size: Slot[int] = EMPTY_SLOT,
) -> tuple[str, ...]:
    """Validate ACLGraph capture sizes under MRV2 rounding or strict ``n * (K + 1)``."""
    k = validate_fia_speculative_tokens(_require_int_spec_k(num_speculative_tokens))
    mode_upper = str(cudagraph_mode or "FULL_DECODE_ONLY").strip().upper()
    if k <= 0 or mode_upper not in FULL_GRAPH_CUDAGRAPH_MODES:
        return ()
    raw = [int(sz) for sz in capture_sizes]
    if not raw:
        return ()
    stride = k + 1
    if use_v2_model_runner and mode_upper in MRV2_SEPARATE_ROUTINE_MODES:
        max_cap = int(max_cudagraph_capture_size.value) if max_cudagraph_capture_size.present else max(raw)
        captured = [_round_up_to_stride(sz, stride) for sz in raw if _round_up_to_stride(sz, stride) <= max_cap]
        if captured:
            return ()
        bad = list(raw)
    else:
        bad = [sz for sz in raw if sz % stride != 0]
    if not bad:
        return ()
    return (
        f"aclgraph_capture_sizes_not_multiples_of_{stride}:{bad}:"
        f"{mode_upper} with num_speculative_tokens={k} requires sizes = n * {stride}",
    )


def build_capture_bucket_rule(
    *,
    cudagraph_mode: str = "FULL_DECODE_ONLY",
    num_speculative_tokens: int = 0,
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
    max_num_batched_tokens: Slot[int] = EMPTY_SLOT,
    batch_sizes: Slot[Sequence[int]] = EMPTY_SLOT,
    explicit_capture_sizes: Slot[Sequence[int]] = EMPTY_SLOT,
    enforce_eager: bool = False,
    enforce_eager_draft: bool = False,
    allow_mixed: bool = False,
    allow_ragged: bool = False,
    use_v2_model_runner: bool = True,
) -> CaptureBucketRule:
    """Build non-lossy L0 ``CaptureBucketRule`` preserving ``FULL_AND_PIECEWISE``."""
    mode = normalize_capture_mode(cudagraph_mode, enforce_eager=enforce_eager)
    eff_k, _ = clamp_fia_speculative_tokens(max(0, int(num_speculative_tokens)))
    stride = eff_k + 1
    eager_scopes = ("draft",) if enforce_eager_draft else ()
    if mode == "none":
        return CaptureBucketRule(
            mode="none",
            units="verify_slots" if eff_k > 0 else "tokens",
            verify_stride=stride,
            max_slots=Slot.of(max(1, int(max_num_seqs)) * stride),
            allow_mixed=allow_mixed,
            allow_ragged=allow_ragged,
            fallback_mode="eager",
            enforce_eager_scopes=eager_scopes,
        )

    full_keys: tuple[int, ...] = ()
    piecewise_keys: tuple[int, ...] = ()
    if explicit_capture_sizes.present:
        explicit_sorted = tuple(sorted({max(1, int(s)) for s in explicit_capture_sizes.value if int(s) > 0}))
        if mode == "piecewise":
            piecewise_keys = explicit_sorted
        elif mode in {"full", "decode_only_graph_capture", "full_and_piecewise"}:
            if eff_k > 0 and use_v2_model_runner and mode in {"decode_only_graph_capture", "full_and_piecewise"} and explicit_sorted:
                max_cap = max(explicit_sorted)
                rounded = tuple(sorted({
                    _round_up_to_stride(sz, stride)
                    for sz in explicit_sorted
                    if _round_up_to_stride(sz, stride) <= max_cap
                }))
                full_keys = rounded or explicit_sorted
            else:
                full_keys = explicit_sorted
            if mode == "full_and_piecewise":
                piecewise_keys = explicit_sorted
    else:
        if mode in {"full", "decode_only_graph_capture", "full_and_piecewise"}:
            full_keys = compute_aclgraph_capture_sizes(
                batch_sizes,
                num_speculative_tokens=eff_k,
                max_num_seqs=max_num_seqs,
                cudagraph_mode=cudagraph_mode,
            )
        if mode in {"piecewise", "full_and_piecewise"}:
            max_decode_slots = max(full_keys) if full_keys else max(1, int(max_num_seqs)) * stride
            if max_num_batched_tokens.present:
                pw_cap = max(1, int(max_num_batched_tokens.value))
            else:
                pw_cap = max(max_decode_slots, DEFAULT_PIECEWISE_TOKEN_TIERS[-1])
            pw_vals = [t for t in DEFAULT_PIECEWISE_TOKEN_TIERS if t <= pw_cap]
            if pw_cap not in pw_vals:
                pw_vals.append(pw_cap)
            for fk in full_keys:
                if fk <= pw_cap and fk not in pw_vals:
                    pw_vals.append(fk)
            piecewise_keys = tuple(sorted(set(pw_vals)))

    if full_keys:
        max_slots = max(full_keys)
    elif piecewise_keys:
        max_slots = max(piecewise_keys)
    else:
        max_slots = max(1, int(max_num_seqs)) * stride

    fallback: CaptureFallback = "piecewise" if mode == "full_and_piecewise" else "eager"
    return CaptureBucketRule(
        mode=mode,
        units="verify_slots" if eff_k > 0 else "tokens",
        full_keys=full_keys,
        piecewise_keys=piecewise_keys,
        verify_stride=stride,
        max_slots=Slot.of(max_slots) if max_slots is not None else Slot(),
        allow_mixed=allow_mixed,
        allow_ragged=allow_ragged,
        fallback_mode=fallback,
        enforce_eager_scopes=eager_scopes,
    )


@dataclass(frozen=True, slots=True)
class RecoverSsmEligibility:
    """Typed structural RecoverSSM eligibility and family-specific validation result."""

    enabled: bool
    explicitly_requested: bool
    policy_kind: str
    kda_owner_layers: tuple[int, ...] = ()
    gdn_owner_layers: tuple[int, ...] = ()
    readiness: str = "shipping"
    source_ref: str = ""
    rejection_reason: str = ""


def _infer_recover_ssm_policy_kind(
    model: ModelSpec,
    *,
    kda_owners: tuple[int, ...],
    gdn_owners: tuple[int, ...],
    other_rec_owners: tuple[int, ...],
    spec_method: str,
) -> str:
    declared = (
        model.cache_policy.recover_ssm_policy_kind
        or _model_label(model.catalog_facts, "recover_ssm_policy_kind")
    ).lower()
    if declared in {"kda_opt_in", "kda_dspark_mrv2", "gdn_v2", "none"}:
        if declared in {"kda_opt_in", "kda_dspark_mrv2"} and not kda_owners:
            raise ModelingError(f"recover_ssm_policy_kind_mismatch_with_layers:{declared}:no_kda_owners")
        if declared == "gdn_v2" and not gdn_owners:
            raise ModelingError(f"recover_ssm_policy_kind_mismatch_with_layers:{declared}:no_gdn_owners")
        return declared
    if kda_owners:
        aux = model.auxiliary.value if model.auxiliary.present else None
        attached = ((aux.dspark.value if aux.dspark.present else None) or (aux.mtp.value if aux.mtp.present else None)) if aux is not None else None
        has_dspark = bool(
            attached is not None
            and (
                attached.kind in {"dspark", "mtp_dspark", "dflash"}
                or attached.noncausal_query_block
                or attached.execution_mode == "block_dspark"
            )
        )
        return "kda_dspark_mrv2" if has_dspark else "kda_opt_in"
    if gdn_owners:
        return "gdn_v2"
    if other_rec_owners:
        return "unsupported_recurrent"
    return "none"


def _expected_mamba_cache_mode(enable_prefix_caching: bool) -> str:
    return "align" if enable_prefix_caching else "none"


@dataclass(frozen=True, slots=True)
class RecoverSsmKvTransfer:
    connector: str
    role: str


def _validate_kda_opt_in_recover_ssm(
    *,
    parallel: ParallelSpec,
    enable_prefix_caching: bool,
    mamba_cache_mode: str,
    kv_transfer_config: Slot[RecoverSsmKvTransfer],
) -> str:
    expected = _expected_mamba_cache_mode(enable_prefix_caching)
    if mamba_cache_mode != expected:
        return f"mamba_cache_mode_mismatch:{mamba_cache_mode}!=expected_{expected}"
    if int(parallel.pp) != 1:
        return f"kda_opt_in_requires_pp1:pp={parallel.pp}"
    eff_dcp = parallel.dcp
    if eff_dcp != 1:
        return f"kda_opt_in_requires_dcp1:dcp={eff_dcp}"
    if parallel.pcp > 1 and (not kv_transfer_config.present or kv_transfer_config.value.role.strip() != "kv_producer"):
        return f"kda_opt_in_pcp_requires_kv_producer:pcp={parallel.pcp}"
    return ""


def _validate_kda_dspark_recover_ssm(
    *,
    method: str,
    enable_prefix_caching: bool,
    mamba_cache_mode: str,
    kv_transfer_config: Slot[RecoverSsmKvTransfer],
    model_runner_v2: bool,
    adaptive_verification: bool,
    conv_state_dim_first: bool,
) -> tuple[str, str, str]:
    if method != "dspark":
        return f"kda_dspark_requires_dspark_method:{method or 'unset'}", "shipping", KIMI_RECOVERSSM_SOURCE_REF
    if not model_runner_v2:
        return "kda_dspark_requires_model_runner_v2", "shipping", KIMI_RECOVERSSM_SOURCE_REF
    if adaptive_verification:
        return "kda_dspark_forbids_adaptive_verification", "shipping", KIMI_RECOVERSSM_SOURCE_REF
    expected = _expected_mamba_cache_mode(enable_prefix_caching)
    if mamba_cache_mode != expected:
        return f"mamba_cache_mode_mismatch:{mamba_cache_mode}!=expected_{expected}", "shipping", KIMI_RECOVERSSM_SOURCE_REF
    if kv_transfer_config.present:
        conn = kv_transfer_config.value.connector.strip()
        if conn not in KDA_DSPARK_ALLOWED_PD_CONNECTORS:
            return f"kda_dspark_unsupported_kv_connector:{conn}", "shipping", KIMI_RECOVERSSM_SOURCE_REF
        if conv_state_dim_first:
            return "kda_dspark_requires_sd_conv_state_layout", "shipping", KIMI_RECOVERSSM_SOURCE_REF
    return "", "shipping", KIMI_RECOVERSSM_SOURCE_REF


def _validate_gdn_recover_ssm(
    model: ModelSpec,
    *,
    parallel: ParallelSpec,
    enable_prefix_caching: bool,
    mamba_cache_mode: str,
    kv_transfer_config: Slot[RecoverSsmKvTransfer] = EMPTY_SLOT,
) -> str:
    expected = _expected_mamba_cache_mode(enable_prefix_caching)
    if mamba_cache_mode != expected:
        return f"mamba_cache_mode_mismatch:{mamba_cache_mode}!=expected_{expected}"
    if kv_transfer_config.present:
        conn = kv_transfer_config.value.connector.strip()
        if conn not in GDN_RECOVERSSM_ALLOWED_PD_CONNECTORS:
            return f"gdn_recoverssm_unsupported_kv_connector:{conn or 'unset'}"
    if (parallel.pp, parallel.dcp, parallel.pcp) != (1, 1, 1):
        return f"gdn_recoverssm_requires_pp1_dcp1_pcp1:pp={parallel.pp}:dcp={parallel.dcp}:pcp={parallel.pcp}"
    if model.activation_dtype != "bf16":
        return "gdn_recoverssm_requires_bf16_activations"
    for layer in model.layer_plans:
        if layer.attention != "gdn":
            continue
        if layer.conv_state_dtype != "bf16" or layer.recurrent_state_dtype not in {"bf16", "fp32"}:
            return f"gdn_recoverssm_requires_bf16_conv_and_bf16_or_fp32_ssm:layer={layer.index}"
        keys = layer.linear_key_heads or layer.linear_heads
        values = layer.linear_value_heads or layer.linear_heads
        if keys < 1 or values < 1 or values % keys or keys % parallel.tp or values % parallel.tp:
            return f"gdn_recoverssm_requires_integral_gqa_tp:layer={layer.index}:keys={keys}:values={values}:tp={parallel.tp}"
    return ""


def validate_recover_ssm_eligibility(
    model: ModelSpec,
    *,
    recover_ssm_arg: Slot[bool],
    track: StackTrack,
    parallel: ParallelSpec,
    spec_method: str,
    proposal_count: int,
    enable_prefix_caching: bool = False,
    mamba_cache_mode: Slot[str] = EMPTY_SLOT,
    kv_transfer_config: Slot[RecoverSsmKvTransfer] = EMPTY_SLOT,
    model_runner_v2: bool = True,
    adaptive_verification: bool = False,
    conv_state_dim_first: bool = False,
    stochastic_rounding: bool = False,
    raw_eager: bool = False,
    active_bindings: Sequence[ManifestBinding] = (),
) -> RecoverSsmEligibility:
    """Validate RecoverSSM eligibility per family with zero model-name heuristics."""
    k = max(0, int(proposal_count))
    kda_owners = tuple(p.index for p in model.layer_plans if str(p.attention).lower() == "kda")
    gdn_owners = tuple(p.index for p in model.layer_plans if str(p.attention).lower() == "gdn")
    other_rec = tuple(
        p.index for p in model.layer_plans
        if int(p.recurrent_state_elements) > 0 and str(p.attention).lower() not in RECOVER_SSM_ELIGIBLE_FAMILIES
    )
    if kda_owners and gdn_owners:
        raise ModelingError("recover_ssm_mixed_kda_gdn_unsupported")
    method = str(spec_method or "").strip().lower()
    policy_kind = _infer_recover_ssm_policy_kind(
        model, kda_owners=kda_owners, gdn_owners=gdn_owners,
        other_rec_owners=other_rec, spec_method=method,
    )
    explicit = recover_ssm_arg.present and recover_ssm_arg.value
    if recover_ssm_arg.present and not recover_ssm_arg.value:
        return RecoverSsmEligibility(False, False, policy_kind, kda_owners, gdn_owners)
    eff_cache_mode = (
        _expected_mamba_cache_mode(enable_prefix_caching)
        if not mamba_cache_mode.present else mamba_cache_mode.value.strip().lower()
    )
    if explicit:
        if raw_eager or track == "eager":
            raise ModelingError("recover_ssm_incompatible_with_raw_eager")
        if stochastic_rounding:
            raise ModelingError("recover_ssm_incompatible_with_stochastic_rounding")
        if policy_kind in {"none", "unsupported_recurrent"}:
            raise ModelingError("recover_ssm_unsupported_recurrent_family")
        if k <= 0:
            raise ModelingError("recover_ssm_requires_positive_spec_k")
    elif k <= 0 or raw_eager or track == "eager" or stochastic_rounding or policy_kind in {"none", "unsupported_recurrent"}:
        return RecoverSsmEligibility(
            False, False, policy_kind, kda_owners, gdn_owners,
            rejection_reason="no_speculative_recurrent_state_recovery_required",
        )
    if policy_kind == "kda_opt_in":
        if method in NONCAUSAL_BLOCK_DRAFT_METHODS:
            if explicit:
                raise ModelingError(f"draft_structure_incompatible_for_speculative_method:{method}:mtp")
            return RecoverSsmEligibility(
                False, False, policy_kind, kda_owners, gdn_owners,
                source_ref="vllm_ascend/models/glm5next/recoverssm_config.py",
                rejection_reason=f"draft_structure_incompatible_for_speculative_method:{method}:mtp",
            )
        if not explicit:
            return RecoverSsmEligibility(
                False, False, policy_kind, kda_owners, gdn_owners,
                source_ref="vllm_ascend/models/glm5next/recoverssm_config.py",
                rejection_reason="kda_opt_in_replayssm_flag_not_set",
            )
        reason = _validate_kda_opt_in_recover_ssm(
            parallel=parallel, enable_prefix_caching=enable_prefix_caching,
            mamba_cache_mode=eff_cache_mode, kv_transfer_config=kv_transfer_config,
        )
        if reason:
            raise ModelingError(f"recover_ssm_topology_ineligible:{reason}")
        return RecoverSsmEligibility(
            True, True, policy_kind, kda_owners, gdn_owners,
            readiness="shipping", source_ref="vllm_ascend/models/glm5next/recoverssm_config.py",
        )
    if policy_kind == "kda_dspark_mrv2":
        if not explicit:
            return RecoverSsmEligibility(
                False, False, policy_kind, kda_owners, gdn_owners,
                readiness="shipping", source_ref=KIMI_RECOVERSSM_SOURCE_REF,
                rejection_reason="kda_dspark_replayssm_flag_not_set",
            )
        reason, readiness, ref = _validate_kda_dspark_recover_ssm(
            method=method,
            enable_prefix_caching=enable_prefix_caching, mamba_cache_mode=eff_cache_mode,
            kv_transfer_config=kv_transfer_config, model_runner_v2=model_runner_v2,
            adaptive_verification=adaptive_verification,
            conv_state_dim_first=conv_state_dim_first,
        )
        if reason:
            raise ModelingError(f"recover_ssm_topology_ineligible:{reason}")
        return RecoverSsmEligibility(True, True, policy_kind, kda_owners, gdn_owners, readiness=readiness, source_ref=ref)
    reason = _validate_gdn_recover_ssm(
        model, parallel=parallel, enable_prefix_caching=enable_prefix_caching,
        mamba_cache_mode=eff_cache_mode, kv_transfer_config=kv_transfer_config,
    )
    if reason:
        if explicit:
            raise ModelingError(f"recover_ssm_topology_ineligible:{reason}")
        return RecoverSsmEligibility(
            False, False, policy_kind, kda_owners, gdn_owners,
            readiness="shipping", source_ref=GDN_RECOVERSSM_SOURCE_REF, rejection_reason=reason,
        )
    return RecoverSsmEligibility(
        True, explicit, policy_kind, kda_owners, gdn_owners, readiness="shipping", source_ref=GDN_RECOVERSSM_SOURCE_REF,
    )


def resolve_recover_ssm_policy(
    model: ModelSpec,
    *,
    track: StackTrack,
    parallel: ParallelSpec,
    spec_method: str,
    proposal_count: int,
    opt_in_replayssm: bool = False,
    enable_prefix_caching: bool = False,
    mamba_cache_mode: Slot[str] = EMPTY_SLOT,
    kv_transfer_config: Slot[RecoverSsmKvTransfer] = EMPTY_SLOT,
    active_bindings: Sequence[ManifestBinding] = (),
    raw_eager: bool = False,
    stochastic_rounding: bool = False,
) -> RecoverSsmPolicy:
    """Resolve upstream RecoverSSM policy through the single structural eligibility validator."""
    kda_owners = tuple(p.index for p in model.layer_plans if str(p.attention).lower() == "kda")
    gdn_owners = tuple(p.index for p in model.layer_plans if str(p.attention).lower() == "gdn")
    if int(proposal_count) <= 0 or (not opt_in_replayssm and not (kda_owners or gdn_owners)):
        return RecoverSsmPolicy(
            enabled=False, kind="none", readiness="shipping", source_ref="",
            owner_count=0, batched_kernel_launches=0,
            reason="no_speculative_recurrent_state_recovery_required",
        )
    if kda_owners and gdn_owners:
        raise ModelingError("recover_ssm_mixed_kda_gdn_unsupported")
    fam_kind = "kda" if kda_owners else ("gdn" if gdn_owners else "none")
    owners = kda_owners if kda_owners else gdn_owners
    method = str(spec_method or "").strip().lower()
    recover_arg = Slot.of(True) if opt_in_replayssm else EMPTY_SLOT
    elig = validate_recover_ssm_eligibility(
        model, recover_ssm_arg=recover_arg, track=track, parallel=parallel,
        spec_method=method, proposal_count=proposal_count,
        enable_prefix_caching=enable_prefix_caching,
        mamba_cache_mode=mamba_cache_mode,
        kv_transfer_config=kv_transfer_config,
        raw_eager=raw_eager, stochastic_rounding=stochastic_rounding,
        active_bindings=active_bindings,
    )
    if not elig.enabled:
        reason = elig.rejection_reason or "recoverssm_not_configured_for_model"
        if track == "eager" and reason == "no_speculative_recurrent_state_recovery_required":
            reason = "eager_track_disables_recoverssm_fusion"
        return RecoverSsmPolicy(
            enabled=False, kind=fam_kind, readiness=elig.readiness,
            source_ref=elig.source_ref, owner_count=0,
            batched_kernel_launches=0, reason=reason,
        )
    if elig.policy_kind == "kda_dspark_mrv2":
        ok_reason = (
            f"kda_dspark_recoverssm_enabled:pcp={parallel.pcp}:pp={parallel.pp}"
            if int(parallel.pcp) > 1 or int(parallel.pp) > 1
            else "kda_dspark_recoverssm_enabled:use_replayssm"
        )
    elif elig.policy_kind == "kda_opt_in":
        ok_reason = "kda_opt_in_use_replayssm_pp1_dcp1"
    else:
        ok_reason = f"gdn_recoverssm_enabled_on_{track}"
    return RecoverSsmPolicy(
        enabled=True, kind=fam_kind, readiness=elig.readiness,
        source_ref=elig.source_ref, owner_count=len(owners),
        batched_kernel_launches=DEFAULT_RECOVER_SSM_BATCHED_LAUNCHES,
        reason=ok_reason,
    )


def build_post_accept_commits(
    policy: RecoverSsmPolicy,
    *,
    recurrent_abi_keys: Sequence[str] = (),
    request_id: str = "req_0",
    slot_id: int = 0,
    accepted_prefix: int = DEFAULT_ACCEPTANCE_PREFIX,
    base_version: int = 0,
    crosses_checkpoint_boundary: bool = False,
) -> tuple[PostAcceptCommitSpec, ...]:
    """Emit batched causal ``PostAcceptCommitSpec`` when RecoverSSM is active."""
    if not policy.enabled or policy.owner_count <= 0:
        return ()
    anchor_key = (
        str(recurrent_abi_keys[0])
        if recurrent_abi_keys
        else f"target.L0.{policy.kind}_recurrent_state"
    )
    next_version = int(base_version) + 1
    return (
        PostAcceptCommitSpec(
            recurrent_abi_key=anchor_key,
            request_id=request_id,
            slot_id=slot_id,
            accepted_prefix=max(0, int(accepted_prefix)),
            base_version=int(base_version),
            published_version=next_version,
            verify_record_ready_event=f"ev.verify_record_ready.{request_id}.v{base_version}",
            acceptance_ready_event=f"ev.acceptance_ready.{request_id}.v{base_version}",
            base_version_ready_event=f"ev.recurrent_state_ready.{request_id}.v{base_version}",
            publish_event=f"ev.recurrent_state_published.{request_id}.v{next_version}",
            dependent_consumer_events=(
                f"ev.token_commit.{request_id}.v{next_version}",
                f"ev.next_step_recurrent_read.{request_id}.v{next_version}",
            ),
            crosses_checkpoint_boundary=bool(crosses_checkpoint_boundary),
            owner_count=policy.owner_count,
            batched_kernel_launches=max(1, policy.batched_kernel_launches),
        ),
    )


def _model_has_builtin_draft(model: ModelSpec | str, family: str) -> bool:
    """Return True strictly when the target model structurally carries a real built-in draft."""
    entry = _load_catalog_model_structurally(model)
    if not entry.present:
        return False
    spec = entry.value
    aux = spec.auxiliary.value if spec.auxiliary.present else None
    if aux is not None and aux.standalone_draft:
        return False
    if family == "dspark":
        return declared_draft_for_method(spec, "dspark") is not None
    if family == "mtp":
        return declared_draft_for_method(spec, "mtp") is not None or (
            (aux is None or not aux.mtp.present) and wire_integer(_model_label(spec.catalog_facts, "num_nextn_predict_layers") or "0", "num_nextn_predict_layers") > 0
        )
    return False


def list_speculative_companions(model_id: str) -> tuple[SpeculativeCompanion, ...]:
    """List all documented speculative decoding options for ``model_id`` (no fabricated fallback)."""
    key = _resolve_spec_model_key(model_id)
    if key in SPECULATIVE_COMPANIONS:
        return SPECULATIVE_COMPANIONS[key]
    return ()


_DRAFT_CONFIG_MAX_BYTES = 262144
_LILICORR_ARCH = "LiLiCorrDraftModel"


def _read_local_draft_config(explicit_draft: str) -> JsonObject:
    if not explicit_draft:
        return {}
    path = Path(explicit_draft)
    cfg_path = path / "config.json" if path.is_dir() else (path if path.is_file() and path.name == "config.json" else None)
    if cfg_path is None or not cfg_path.is_file():
        return {}
    try:
        if cfg_path.stat().st_size > _DRAFT_CONFIG_MAX_BYTES:
            raise ModelingError(f"draft_config_size_exceeds_metadata_limit:{cfg_path}")
        data = parse_json(cfg_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, ValueError, UnicodeError) as exc:
        raise ModelingError(f"draft_config_unreadable:{cfg_path}:{type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ModelingError(f"draft_config_requires_object:{cfg_path}")
    return data


def _match_companion_by_draft(
    candidates: Sequence[SpeculativeCompanion],
    explicit_draft: str,
    hw: str,
    draft_archs: Sequence[str] = (),
) -> Slot[SpeculativeCompanion]:
    draft_low = explicit_draft.strip().casefold()
    if draft_low:
        match = next((cand for cand in candidates if draft_low in {
            cand.draft_model.casefold(), cand.draft_model_for_hw(hw).casefold(),
        }), None)
        if match is not None:
            return Slot.of(match)
        if "/" not in draft_low:
            match = next((cand for cand in candidates
                          if cand.draft_model.casefold().rsplit("/", 1)[-1] == draft_low), None)
            if match is not None:
                return Slot.of(match)
    arch_set = {arch.strip() for arch in draft_archs}
    for cand in candidates:
        if cand.draft_architecture and cand.draft_architecture in arch_set:
            return Slot.of(cand)
    return EMPTY_SLOT


def _select_speculative_companion(
    key: str,
    model_id: str,
    hw: str,
    companions: tuple[SpeculativeCompanion, ...],
    *,
    model: ModelSpec | str,
    method: Slot[str],
    num_speculative_tokens: Slot[int],
    explicit_draft: str,
    draft_archs: Sequence[str],
) -> tuple[SpeculativeCompanion, bool]:
    if method.present and method.value:
        req_m = method.value.strip().lower()
        requested_dflash2 = req_m == "dflash2"
        if requested_dflash2:
            req_m = "dflash"
        if req_m in ASCEND_V2_REJECTED_SPECULATIVE_METHODS:
            raise ModelingError(f"unsupported_speculative_method_on_ascend_v2:{req_m}")
        if not is_supported_speculative_method(req_m):
            raise ModelingError(f"unsupported_speculative_method:{req_m}")
        method_matches = [
            c for c in companions
            if c.method == req_m
            and (not requested_dflash2 or c.draft_architecture == _DFLASH2_ARCH)
        ]
        if req_m in ZERO_NEURAL_DRAFT_METHODS:
            matched_zero = next((c for c in companions if c.method in ZERO_NEURAL_DRAFT_METHODS), None)
            default_k = matched_zero.num_speculative_tokens if matched_zero is not None else NGRAM_DEFAULT_K
            lookup_max = matched_zero.prompt_lookup_max if matched_zero is not None else DEFAULT_PROMPT_LOOKUP_MAX
            return (
                _c(
                    key or str(model_id), req_m, "",
                    num_speculative_tokens.value_or(default_k),
                    is_builtin=True, k_min=1, k_max=MAX_SPECULATIVE_TOKENS,
                    prompt_lookup_max=lookup_max, doc=_DOC_SD,
                ),
                False,
            )
        draft_hit = (
            _match_companion_by_draft(method_matches, explicit_draft, hw, draft_archs)
            if ((explicit_draft or draft_archs) and method_matches)
            else EMPTY_SLOT
        )
        if draft_hit.present:
            return draft_hit.value, True
        if requested_dflash2 and (not method_matches or explicit_draft or draft_archs):
            raise ModelingError("draft_structure_required_for_speculative_method:dflash2")
        if explicit_draft:
            is_lilicorr = _LILICORR_ARCH in draft_archs
            base_match = method_matches[0] if method_matches else None
            default_k = (
                DFLASH_DEFAULT_K if is_lilicorr
                else (base_match.num_speculative_tokens if base_match is not None else DEFAULT_MTP_K)
            )
            tp_policy = (
                base_match.draft_tp_policy
                if base_match is not None
                else ("match_target" if req_m in {"eagle", "eagle3", "draft_model"} else "auto")
            )
            return (
                _c(
                    key or str(model_id), req_m, explicit_draft,
                    num_speculative_tokens.value_or(default_k),
                    is_builtin=False, k_min=1,
                    k_max=DFLASH_DEFAULT_K if is_lilicorr else MAX_SPECULATIVE_TOKENS,
                    draft_tp_policy=tp_policy,
                    draft_kv_on_fp8=(base_match.draft_kv_dtype_on_fp8_target if base_match is not None else ""),
                    enforce_eager=Slot.of(True) if is_lilicorr else EMPTY_SLOT,
                    no_prefix_cache=(req_m in NONCAUSAL_BLOCK_DRAFT_METHODS),
                    pd_match=is_hybrid_recurrent_model(model) or req_m in NONCAUSAL_BLOCK_DRAFT_METHODS,
                    draft_arch=_LILICORR_ARCH if is_lilicorr else (draft_archs[0] if draft_archs else ""),
                ),
                is_lilicorr,
            )
        if method_matches:
            matched = method_matches[0]
            if not matched.is_builtin and not matched.draft_model_for_hw(hw):
                raise ModelingError(f"draft_structure_required_for_speculative_method:{req_m}")
            return matched, True
        if req_m in {"eagle", "eagle3"} and isinstance(model, ModelSpec):
            declared = declared_draft_for_method(model, req_m)
            if declared.present:
                checkpoint = declared.value.checkpoint_repo
                if checkpoint:
                    return _c(key or model_id, req_m, checkpoint, EAGLE3_DEFAULT_K,
                              draft_tp_policy="match_target"), True
        if is_mtp_speculative_method(req_m) and _model_has_builtin_draft(model, "mtp"):
            return (
                _c(
                    key or str(model_id), req_m, "",
                    num_speculative_tokens.value_or(DEFAULT_MTP_K),
                    is_builtin=True, pd_match=is_hybrid_recurrent_model(model),
                ),
                False,
            )
        if req_m in NONCAUSAL_BLOCK_DRAFT_METHODS and _model_has_builtin_draft(model, "dspark"):
            return (
                _c(
                    key or str(model_id), req_m, "",
                    num_speculative_tokens.value_or(DEFAULT_DSPARK_K),
                    is_builtin=True, draft_kv_on_fp8="bfloat16", pd_match=True,
                ),
                False,
            )
        raise ModelingError(f"draft_structure_required_for_speculative_method:{req_m}")
    if companions:
        draft_hit = _match_companion_by_draft(companions, explicit_draft, hw, draft_archs) if (explicit_draft or draft_archs) else EMPTY_SLOT
        return draft_hit.value_or(companions[0]), not explicit_draft or draft_hit.present
    if _model_has_builtin_draft(model, "dspark"):
        return (
            _c(
                key or str(model_id), "dspark", "",
                num_speculative_tokens.value_or(DEFAULT_DSPARK_K),
                is_builtin=True, draft_kv_on_fp8="bfloat16", pd_match=True,
            ),
            False,
        )
    if _model_has_builtin_draft(model, "mtp"):
        return (
            _c(
                key or str(model_id), "mtp", "",
                num_speculative_tokens.value_or(DEFAULT_MTP_K),
                is_builtin=True, pd_match=is_hybrid_recurrent_model(model),
            ),
            False,
        )
    raise ModelingError(f"draft_structure_required_for_speculative_companion:{key or model_id}")


def _build_speculative_config(
    selected: SpeculativeCompanion,
    *,
    hw: str,
    tp: int,
    eff_k: int,
    target_kv_dtype: str,
    draft_model: Slot[str],
    dspark_c8_mla: bool = False,
) -> tuple[str, Slot[int], str, JsonObject]:
    resolved_draft = draft_model.value_or('') or selected.draft_model_for_hw(hw)
    if selected.draft_tp_policy == "one":
        draft_tp: Slot[int] = Slot.of(1)
    elif selected.draft_tp_policy == "match_target" or selected.method in {"eagle", "eagle3"}:
        draft_tp = Slot.of(tp)
    else:
        draft_tp = EMPTY_SLOT
    kv_lower = target_kv_dtype.strip().lower() if target_kv_dtype else ""
    if not kv_lower:
        raise ModelingError("speculative_target_kv_dtype_required")
    if dspark_c8_mla and selected.method == "dspark" and hw in {"a3", "a5"}:
        draft_kv = "fp8_e4m3" if hw == "a5" else "int8"
    else:
        needs_bf16_draft_kv = bool(
            selected.draft_kv_dtype_on_fp8_target
            and (
                kv_lower in {"fp8", "fp8_e4m3", "mxfp8"}
                or (hw in A2_A3_INT_ONLY_FAMILIES and kv_lower in {"int8", "c8"} and selected.method == "dspark")
            )
        )
        draft_kv = selected.draft_kv_dtype_on_fp8_target if needs_bf16_draft_kv else ""
    spec_cfg: JsonObject = {
        "method": selected.method,
        "num_speculative_tokens": eff_k,
    }
    if resolved_draft:
        spec_cfg["model"] = resolved_draft
    if draft_tp.present:
        spec_cfg["draft_tensor_parallel_size"] = draft_tp.value
    if draft_kv:
        spec_cfg["kv_cache_dtype"] = draft_kv
    if selected.draft_sample_method:
        spec_cfg["draft_sample_method"] = selected.draft_sample_method
    if selected.enforce_eager_draft.present:
        spec_cfg["enforce_eager"] = selected.enforce_eager_draft.value
    if selected.prompt_lookup_max > 0:
        spec_cfg["prompt_lookup_max"] = selected.prompt_lookup_max
    return resolved_draft, draft_tp, draft_kv, spec_cfg


def resolve_speculative_companion(
    model_id: str,
    *,
    target_tp: int = 1,
    target_kv_dtype: str = "bf16",
    hw_family: str = "a5",
    method: Slot[str] = EMPTY_SLOT,
    num_speculative_tokens: Slot[int] = EMPTY_SLOT,
    draft_model: Slot[str] = EMPTY_SLOT,
    draft_architecture: Slot[str] = EMPTY_SLOT,
    dspark_c8_mla: bool = False,
    model_spec: Slot[ModelSpec] = EMPTY_SLOT,
) -> ResolvedSpeculativeCompanion:
    """Resolve the primary or method-selected speculative companion with Ascend rules applied."""
    key = _resolve_spec_model_key(model_id)
    hw = normalize_hw_family(hw_family)
    tp = max(1, int(target_tp))
    model: ModelSpec | str = model_spec.value if model_spec.present else key or model_id
    companions = list_speculative_companions(key)
    warnings: list[str] = []
    explicit_draft = draft_model.value_or("").strip()
    local_config = _read_local_draft_config(explicit_draft)
    raw_archs = local_config.get("architectures")
    draft_archs = [str(arch).strip() for arch in raw_archs] if isinstance(raw_archs, list) else []
    if draft_architecture.present and draft_architecture.value.strip():
        draft_archs.insert(0, draft_architecture.value.strip())
    selected, matched_companion_exact = _select_speculative_companion(
        key, model_id, hw, companions,
        model=model, method=method, num_speculative_tokens=num_speculative_tokens,
        explicit_draft=explicit_draft, draft_archs=draft_archs,
    )
    selector = Slot.of(explicit_draft) if explicit_draft else EMPTY_SLOT
    if explicit_draft and "/" not in explicit_draft and (
        selected.draft_model.casefold().rsplit("/", 1)[-1] == explicit_draft.casefold()
    ):
        selector = Slot.of(selected.draft_model_for_hw(hw))
    draft_geometry = _COMPANION_DRAFT_GEOMETRY.get(selector.value_or(selected.draft_model_for_hw(hw)).casefold())
    if local_config and (
        "transformer_layer_config" in local_config or "DFlashDraftModel" in draft_archs
        or _DFLASH2_ARCH in draft_archs
    ):
        draft_geometry = CompanionDraft.from_checkpoint_config(local_config)
    if method.value_or("").strip().lower() == "dflash2" and (
        draft_geometry is None or not draft_geometry.scorer.present
        or draft_geometry.scorer.value.variant != "dflash2"
    ):
        raise ModelingError("draft_structure_required_for_speculative_method:dflash2")
    if num_speculative_tokens.present:
        eff_k = validate_fia_speculative_tokens(_require_int_spec_k(num_speculative_tokens.value))
        if (
            (matched_companion_exact or selected.method == "eagle3")
            and selected.method not in ZERO_NEURAL_DRAFT_METHODS
            and eff_k > selected.max_speculative_tokens
        ):
            raise ModelingError(
                f"speculative_tokens_exceed_companion_limit:{selected.draft_model or selected.method}:"
                f"k={eff_k}>max={selected.max_speculative_tokens}"
            )
    else:
        eff_k, clamp_warn = clamp_fia_speculative_tokens(_require_int_spec_k(selected.num_speculative_tokens))
        if clamp_warn.present:
            warnings.append(clamp_warn.value)
    resolved_draft, draft_tp, draft_kv, spec_cfg = _build_speculative_config(
        selected, hw=hw, tp=tp, eff_k=eff_k,
        target_kv_dtype=target_kv_dtype, draft_model=selector,
        dspark_c8_mla=dspark_c8_mla and (draft_geometry is None or draft_geometry.architecture != "swa"),
    )
    if hw == "a2" and is_hybrid_recurrent_model(model) and (eff_k + 1) >= A2_GDN_STRIDED_RECURRENT_MIN_VERIFY_TOKENS:
        warnings.append(
            f"a2_gdn_strided_recurrent_workaround:verify_tokens={eff_k + 1}:"
            "A2 BF16 GDN >= 9 verify tokens uses strided Triton recurrent update"
        )
    alts = tuple(c for c in companions if c != selected)
    return ResolvedSpeculativeCompanion(
        canonical_model=key, hw_family=hw, companion=selected,
        method=selected.method, draft_model=resolved_draft,
        num_speculative_tokens=eff_k, draft_tensor_parallel_size=draft_tp,
        draft_kv_cache_dtype=draft_kv, speculative_config=spec_cfg,
        alternatives=alts, warnings=tuple(warnings),
        block_scorer=draft_geometry.scorer if draft_geometry is not None else EMPTY_SLOT,
        draft_geometry=Slot.of(draft_geometry) if draft_geometry is not None else EMPTY_SLOT,
    )


def _apply_builtin_draft_kv_dtype(
    model: ModelSpec, resolved: ResolvedSpeculativeCompanion,
) -> ModelSpec:
    if not resolved.draft_kv_cache_dtype or not model.auxiliary.present:
        return model
    aux = model.auxiliary.value
    is_block = resolved.method in NONCAUSAL_BLOCK_DRAFT_METHODS
    slot = aux.dspark if is_block else aux.mtp
    if not slot.present or slot.value.kv_dtype:
        return model
    normalized_kv = parse_dtype_code(resolved.draft_kv_cache_dtype).value
    updated = Slot.of(replace(slot.value, kv_dtype=normalized_kv))
    new_aux = replace(aux, dspark=updated) if is_block else replace(aux, mtp=updated)
    return replace(model, auxiliary=Slot.of(new_aux))


def attach_speculative_companion(
    model: ModelSpec, resolved: ResolvedSpeculativeCompanion,
) -> ModelSpec:
    """Attach the selected external checkpoint in its serial or block draft slot."""
    if resolved.companion.is_builtin or not resolved.draft_model:
        return declare_native_auxiliary_plans(_apply_builtin_draft_kv_dtype(model, resolved))
    geometry = (
        resolved.draft_geometry.value if resolved.draft_geometry.present
        else _COMPANION_DRAFT_GEOMETRY.get(resolved.draft_model.casefold())
    )
    draft_slot: Slot[DraftSpec] = EMPTY_SLOT
    if geometry is not None:
        draft = geometry.bind(model, resolved.draft_model)
        draft_slot = Slot.of(draft)
    elif resolved.method == "draft_model" and resolved.draft_model.casefold() == _QWEN3_STANDALONE_DRAFT.casefold():
        from mindie_agent.sim.model_catalog import qwen3_standalone_draft

        draft_slot = Slot.of(qwen3_standalone_draft())
    else:
        companion = _match_companion_by_draft(
            (resolved.companion, *resolved.alternatives), resolved.draft_model, resolved.hw_family,
        )
        if companion.present and companion.value.draft_uses_mla:
            draft_slot = kimi_dspark_for_checkpoint(model, resolved.draft_model)
            if draft_slot.present:
                bound = replace(draft_slot.value, checkpoint_repo=resolved.draft_model)
                profile = MLA_COMPANION_PROFILES.get(resolved.draft_model.casefold())
                draft_slot = Slot.of(profile.bind(bound, model) if profile is not None else bound)
        if not draft_slot.present:
            declared = declared_draft_for_method(model, resolved.method)
            if declared.present and declared.value.checkpoint_repo == resolved.draft_model:
                draft_slot = declared
    if not draft_slot.present:
        return model
    draft = draft_slot.value
    if resolved.draft_kv_cache_dtype:
        draft = replace(draft, kv_dtype=parse_dtype_code(resolved.draft_kv_cache_dtype).value)
    if not draft_compatible_with_spec_method(draft, resolved.method):
        raise ModelingError(f"draft_structure_incompatible_with_speculative_method:{resolved.method}")
    aux = (model.auxiliary.value if model.auxiliary.present else None) or AuxiliarySpec()
    if resolved.method in NONCAUSAL_BLOCK_DRAFT_METHODS:
        aux = replace(aux, dspark=Slot.of(draft))
    else:
        aux = replace(aux, mtp=Slot.of(draft))
    return declare_native_auxiliary_plans(replace(model, auxiliary=Slot.of(aux)))


_UNNAMED_COMPANION_TARGETS = {
    "eagle3": ("qwen3-8b", "qwen3-30b-a3b", "qwen3-32b"),
    "dflash": ("qwen3.5-27b",),
    "dflash2": ("qwen3.8-27b",),
    "draft_model": ("qwen3-30b-a3b",),
}


def _companion_target_geometry(model: ModelSpec) -> tuple[str | int, ...]:
    raw_layers = _model_label(model.catalog_facts, "source_body_layers")
    layers = wire_integer(raw_layers, "source_body_layers") if raw_layers else model.body_layers or model.layers
    return (
        model.attention, layers, model.hidden_size, model.intermediate_size, model.vocab_size,
        model.num_heads, model.num_kv_heads, model.head_dim, model.num_experts,
    )


def _default_companion_target(model: ModelSpec, method: str) -> str:
    key = _resolve_spec_model_key(model.name)
    if key in SPECULATIVE_COMPANIONS:
        return key
    candidates = _UNNAMED_COMPANION_TARGETS.get(method, ())
    if not candidates:
        return key
    from mindie_agent.sim.catalog.loading import has_builtin_model, load_model

    if has_builtin_model(key):
        return key
    geometry = _companion_target_geometry(model)
    # Qwen3.5 and Qwen3.8 27B share a target geometry. For an anonymous config,
    # the requested method determines the block checkpoint.
    return next(
        (candidate for candidate in candidates if _companion_target_geometry(load_model(candidate)) == geometry),
        key,
    )


def attach_default_speculative_companion(
    model: ModelSpec, method: str, *, hw_family: str, tp: int, proposals: int,
    draft_model: Slot[str] = EMPTY_SLOT,
) -> ModelSpec:
    """Attach a registered default when the target has no compatible draft."""
    aux = model.auxiliary.value if model.auxiliary.present else None
    runtime_method = "dflash" if method == "dflash2" else method
    if aux is not None:
        if aux.standalone_draft:
            return model
        existing = aux.dspark if method == "dflash2" else declared_draft_for_method(model, runtime_method)
        if existing.present and not draft_model.present:
            if method != "dflash2":
                target_key = _default_companion_target(model, method)
                primary_companion = next(
                    (c for c in list_speculative_companions(target_key) if c.method == method and c.is_primary),
                    None,
                )
                primary_profiled = (
                    primary_companion is not None
                    and (
                        primary_companion.draft_model.casefold() in MLA_COMPANION_PROFILES
                        or primary_companion.draft_model.casefold() in _COMPANION_DRAFT_GEOMETRY
                    )
                )
                if existing.value.checkpoint_repo or not primary_profiled:
                    if (
                        not existing.value.checkpoint_repo
                        and not existing.value.kv_dtype
                        and model.quant.present
                        and (
                            (
                                primary_companion is not None
                                and primary_companion.is_builtin
                                and bool(primary_companion.draft_kv_dtype_on_fp8_target)
                            )
                            or (
                                runtime_method in NONCAUSAL_BLOCK_DRAFT_METHODS
                                and _model_has_builtin_draft(model, "dspark")
                            )
                        )
                    ):
                        resolved_existing = resolve_speculative_companion(
                            target_key, method=Slot.of(method), hw_family=hw_family, target_tp=tp,
                            target_kv_dtype=model.quant.value.kv_dtype,
                            num_speculative_tokens=Slot.of(proposals),
                            model_spec=Slot.of(model),
                        )
                        return attach_speculative_companion(model, resolved_existing)
                    return model
            else:
                scorer = existing.value.block_scorer
                if scorer.present and scorer.value.variant == "dflash2":
                    return model
        if (not draft_model.present and runtime_method in {"eagle", "eagle3", "draft_model"}
                and aux.mtp.present and aux.mtp.value.kind != "mtp"):
            return model
    target = _default_companion_target(model, method)
    if (not draft_model.present and method != "dflash2"
            and not any(c.method == method for c in list_speculative_companions(target))):
        return model
    resolved = resolve_speculative_companion(
        target, method=Slot.of(method), hw_family=hw_family, target_tp=tp,
        target_kv_dtype=model.quant.value.kv_dtype, num_speculative_tokens=Slot.of(proposals),
        model_spec=Slot.of(model), draft_model=draft_model,
    )
    attached = attach_speculative_companion(model, resolved)
    if draft_model.present and attached is model and not resolved.companion.is_builtin:
        raise ModelingError(f"draft_structure_required_for_speculative_method:{resolved.spec_method}")
    return attached


def _collective_and_isa_guidance(hw_family: str, *, tp: int, ep: int, pp: int) -> tuple[str, str]:
    hw = normalize_hw_family(hw_family)
    if hw == "a2":
        tp_note = (
            f"TP={tp} crosses single-node 8-card HCCS domain onto RoCE; keep TP <= {A2_MAX_INTRA_NODE_TP}"
            if tp > A2_MAX_INTRA_NODE_TP else
            f"TP={tp} fits inside single-node 8-card HCCS AIV full-mesh; cross-node traffic (EP={ep}, PP={pp}) rides RoCE"
        )
        isa = (
            "Atlas A2 (910B): INT8 (W8A8_DYNAMIC) / INT4 routed experts (W4A8_DYNAMIC) + "
            "C8 INT8 KV cache only; enable FRACTAL_NZ weight layout for integer weight ABIs."
        )
        return tp_note, isa
    if hw == "a3":
        node_note = (
            f"Atlas A3 dual-Die (910C, {A3_DUAL_DIE_NODE_RANKS} dies/node): align TP={tp} pairs "
            f"across intra-package SIO links, use HCCS_SW AIV expansion, and select eligible MC2 for EP={ep}."
        )
        isa = (
            "Atlas A3 (910C dual-Die): INT8 (W8A8_DYNAMIC) / INT4 routed experts (W4A8_DYNAMIC) + "
            "C8 INT8 KV cache only; enable FRACTAL_NZ weight layout for integer weight ABIs."
        )
        return node_note, isa
    if hw == "a5":
        coll = (
            f"Atlas A5 (950DT/950PR, DAV_3510): hardware CCU + UB-Direct fabric across TP={tp}, EP={ep}, PP={pp}."
        )
        isa = (
            "Atlas A5 (950DT/950PR): native MXFP8/MXFP4 Tensor Cores (group=32, E8M0) and FP8 KV cache; "
            "keep DSpark/EAGLE3 draft kv_cache_dtype=bfloat16 when target KV is fp8."
        )
        return coll, isa
    return (
        f"Hardware ({hw_family}): TP={tp}, EP={ep}, PP={pp}.",
        "Use declared device compute precision and KV cache formats.",
    )


def build_pd_spec_configs(
    resolved: ResolvedSpeculativeCompanion, *, is_hybrid: bool,
) -> tuple[JsonObject, JsonObject, str]:
    """Build Prefill and Decode speculative configs enforcing matching-K for hybrid/DSpark."""
    base_d = dict(resolved.speculative_config)
    base_p = dict(resolved.speculative_config)
    must_match = bool(is_hybrid or resolved.companion.pd_matching_spec_tokens or resolved.method == "dspark")
    if must_match:
        base_p["enforce_eager"] = True
        rule = (
            f"pd_spec_rule_matching_k:hybrid_or_dspark requires num_speculative_tokens="
            f"{resolved.num_speculative_tokens} on both Prefill and Decode nodes"
        )
    else:
        base_p["num_speculative_tokens"] = 1
        base_p["enforce_eager"] = True
        rule = (
            f"pd_spec_rule_asymmetric_p1_dk:pure_attention sets num_speculative_tokens=1 on Prefill "
            f"and {resolved.num_speculative_tokens} on Decode"
        )
    return base_p, base_d, rule


def _resolve_va_weight_nz_mode(
    hw: str,
    *,
    weight_nz_mode: Slot[int],
    enable_weight_nz_layout: Slot[bool],
    warnings: list[str],
) -> Slot[int]:
    if weight_nz_mode.present:
        value = weight_nz_mode.value
        if isinstance(value, bool) or value not in VALID_WEIGHT_NZ_MODES:
            raise ModelingError(f"weight_nz_mode_invalid:{weight_nz_mode!r}")
        return Slot.of(value)
    if enable_weight_nz_layout.present:
        requested = WEIGHT_NZ_MODE_QUANT if enable_weight_nz_layout.value else WEIGHT_NZ_MODE_DISABLED
        if hw in A2_A3_INT_ONLY_FAMILIES:
            return Slot.of(requested)
        if requested != WEIGHT_NZ_MODE_DISABLED:
            warnings.append(f"weight_nz_mode_not_applicable_on_{hw}")
        return EMPTY_SLOT
    return Slot.of(WEIGHT_NZ_MODE_QUANT) if hw in A2_A3_INT_ONLY_FAMILIES else EMPTY_SLOT


def _validate_va_replayssm(
    loaded_model: Slot[ModelSpec],
    resolved: Slot[ResolvedSpeculativeCompanion],
    *,
    enable_speculative: bool,
    eff_k: int,
    spec_method: Slot[str],
    dp: int,
    tp: int,
    pp: int,
    ep: int,
    dcp: int,
    pcp: int,
    pd_disaggregated: bool,
    pd_role: str,
) -> None:
    if not enable_speculative or eff_k <= 0:
        raise ModelingError("replayssm_requires_speculative_decoding")
    if not loaded_model.present:
        if pp != 1:
            raise ModelingError(f"replayssm_requires_pp_1:got_pp={pp}")
        return
    eff_spec_method = resolved.value.method if resolved.present else spec_method.value_or("")
    no_prefix = resolved.present and resolved.value.companion.requires_no_prefix_caching
    kv_xfer_for_check: Slot[RecoverSsmKvTransfer] = EMPTY_SLOT
    if pd_disaggregated:
        role_low = str(pd_role or "decode").strip().lower().removeprefix("pd_")
        kv_xfer_for_check = Slot.of(RecoverSsmKvTransfer(
            connector="MooncakeConnectorV2",
            role="kv_producer" if role_low == "prefill" else "kv_consumer",
        ))
    validate_recover_ssm_eligibility(
        loaded_model.value,
        recover_ssm_arg=Slot.of(True),
        track="shipping",
        parallel=ParallelSpec(
            dp=max(1, int(dp)), tp=max(1, int(tp)), pp=max(1, int(pp)),
            ep=max(1, int(ep)), cp=Slot.of(max(1, int(dcp))), pcp=max(1, int(pcp)),
        ),
        spec_method=eff_spec_method,
        proposal_count=eff_k,
        enable_prefix_caching=not no_prefix,
        kv_transfer_config=kv_xfer_for_check,
    )


def _build_va_cli_flags(
    *,
    load_strat: str,
    ep: int,
    ep_filter: bool,
    mm_cache: Slot[int],
    eff_kv: str,
    resolved: Slot[ResolvedSpeculativeCompanion],
    enable_replayssm: bool,
    comp_cfg: Mapping[str, JsonValue],
    spec_cfg: Mapping[str, JsonValue],
    add_cfg: Mapping[str, JsonValue],
    rules: list[str],
) -> tuple[str, ...]:
    flags: list[str] = [f"--safetensors-load-strategy {load_strat}"]
    if ep_filter:
        flags.append("--enable-ep-weight-filter")
        rules.append(f"enable_ep_weight_filter:ep={ep}")
    if mm_cache.present:
        flags.append(f"--mm-processor-cache-gb {mm_cache.value}")
        rules.append("mm_processor_cache_gb_0_text_only")
    if eff_kv in {"int8", "fp8", "fp8_e4m3", "mxfp8"}:
        cli_kv = "fp8" if eff_kv == "fp8_e4m3" else eff_kv
        flags.append(f"--kv-cache-dtype {cli_kv}")
    if resolved.present and resolved.value.companion.requires_no_prefix_caching:
        flags.append("--no-enable-prefix-caching")
        rules.append("no_enable_prefix_caching_for_block_drafter")
    if enable_replayssm:
        flags.append("--use-replayssm")
    flags.append(f"--compilation-config '{encode_json(project_json(comp_cfg), compact=True, ensure_ascii=True)}'")
    if spec_cfg:
        flags.append(f"--speculative-config '{encode_json(project_json(spec_cfg), compact=True, ensure_ascii=True)}'")
    if add_cfg:
        flags.append(f"--additional-config '{encode_json(project_json(add_cfg), compact=True, ensure_ascii=True)}'")
    return tuple(flags)


def build_va_serving_rules(
    model_id: str,
    *,
    hw_family: str = "a5",
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    pp: int = 1,
    dcp: int = 1,
    pcp: int = 1,
    target_kv_dtype: str = "bf16",
    enable_speculative: bool = True,
    spec_method: Slot[str] = EMPTY_SLOT,
    num_speculative_tokens: Slot[int] = EMPTY_SLOT,
    draft_model: Slot[str] = EMPTY_SLOT,
    cudagraph_mode: str = "FULL_DECODE_ONLY",
    batch_sizes: Slot[Sequence[int]] = EMPTY_SLOT,
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
    pd_disaggregated: bool = False,
    pd_role: str = "colocated",
    text_only_serving: bool = True,
    is_hybrid_recurrent: Slot[bool] = EMPTY_SLOT,
    is_multimodal: Slot[bool] = EMPTY_SLOT,
    safetensors_load_strategy: Slot[str] = EMPTY_SLOT,
    weight_nz_mode: Slot[int] = EMPTY_SLOT,
    enable_weight_nz_layout: Slot[bool] = EMPTY_SLOT,
    enable_cpu_binding: bool = True,
    enable_replayssm: bool = False,
    model_spec: Slot[ModelSpec] = EMPTY_SLOT,
) -> VaServingRules:
    """Validate and emit official vLLM-Ascend speculative, ACLGraph, and loading rules."""
    key = _resolve_spec_model_key(model_id)
    hw = normalize_hw_family(hw_family)
    loaded_model = model_spec if model_spec.present else _load_catalog_model_structurally(key)
    hybrid = is_hybrid_recurrent.value if is_hybrid_recurrent.present else is_hybrid_recurrent_model(loaded_model.value if loaded_model.present else key)
    multimodal = is_multimodal.value if is_multimodal.present else is_multimodal_model(loaded_model.value if loaded_model.present else key)
    warnings: list[str] = []
    rules: list[str] = []
    kv_lower = target_kv_dtype.strip().lower() if target_kv_dtype else ""
    if not kv_lower:
        raise ModelingError("speculative_target_kv_dtype_required")
    if hw in A2_A3_INT_ONLY_FAMILIES and kv_lower in {"fp8", "fp8_e4m3", "mxfp8"}:
        raise ModelingError(f"kv_cache_dtype_unsupported_on_hardware:{hw}:{target_kv_dtype}")
    eff_kv = "int8" if kv_lower == "c8" else kv_lower
    resolved: Slot[ResolvedSpeculativeCompanion] = EMPTY_SLOT
    spec_cfg: JsonObject = {}
    p_spec_cfg: JsonObject = {}
    d_spec_cfg: JsonObject = {}
    eff_k = 0
    if enable_speculative:
        companion = resolve_speculative_companion(
            key, target_tp=tp, target_kv_dtype=eff_kv, hw_family=hw,
            method=spec_method, num_speculative_tokens=num_speculative_tokens,
            draft_model=draft_model, model_spec=loaded_model,
        )
        resolved = Slot.of(companion)
        warnings.extend(companion.warnings)
        eff_k = companion.num_speculative_tokens
        rules.append(f"fia_16_token_ceiling_checked:K={eff_k}")
        if companion.draft_tensor_parallel_size.present:
            rules.append(f"draft_tp_rule:{companion.method}:draft_tp={companion.draft_tensor_parallel_size.value}")
        if pd_disaggregated:
            p_spec_cfg, d_spec_cfg, pd_rule = build_pd_spec_configs(companion, is_hybrid=hybrid)
            rules.append(pd_rule)
            role_low = str(pd_role or "decode").strip().lower().removeprefix("pd_")
            if role_low not in {"prefill", "decode"}:
                raise ModelingError(f"unsupported_pd_role:{pd_role!r}")
            spec_cfg = dict(p_spec_cfg if role_low == "prefill" else d_spec_cfg)
            eff_k = wire_integer(spec_cfg.get("num_speculative_tokens", eff_k), "num_speculative_tokens")
        else:
            spec_cfg = dict(companion.speculative_config)
    if enable_replayssm:
        _validate_va_replayssm(
            loaded_model, resolved, enable_speculative=enable_speculative, eff_k=eff_k,
            spec_method=spec_method, dp=dp, tp=tp, pp=pp, ep=ep, dcp=dcp, pcp=pcp,
            pd_disaggregated=pd_disaggregated, pd_role=pd_role,
        )
        rules.append("kda_recoverssm_enabled")
    capture_sizes = compute_aclgraph_capture_sizes(
        batch_sizes, num_speculative_tokens=eff_k,
        max_num_seqs=max_num_seqs, cudagraph_mode=cudagraph_mode,
    )
    mode = (cudagraph_mode or "FULL_DECODE_ONLY").upper()
    comp_cfg: JsonObject = {
        "cudagraph_mode": mode,
        "cudagraph_capture_sizes": list(capture_sizes),
    }
    if eff_k > 0 and mode in FULL_GRAPH_CUDAGRAPH_MODES:
        rules.append(f"aclgraph_capture_multiples_of_{eff_k + 1}")
    resolved_nz_mode = _resolve_va_weight_nz_mode(
        hw, weight_nz_mode=weight_nz_mode,
        enable_weight_nz_layout=enable_weight_nz_layout, warnings=warnings,
    )
    add_cfg: JsonObject = {}
    if enable_cpu_binding:
        add_cfg["enable_cpu_binding"] = True
        rules.append("enable_cpu_binding")
    if resolved_nz_mode.present:
        add_cfg["weight_nz_mode"] = resolved_nz_mode.value
        if resolved_nz_mode.value != WEIGHT_NZ_MODE_DISABLED:
            rules.append(f"weight_nz_mode={resolved_nz_mode.value}")
    load_strat = safetensors_load_strategy.value_or("")
    if not load_strat and loaded_model.present:
        load_strat = _model_label(loaded_model.value.catalog_facts, "safetensors_load_strategy")
    load_strat = (load_strat or "prefetch").strip().lower()
    ep_filter = int(ep) >= EP_WEIGHT_FILTER_MIN_EP
    mm_cache = Slot.of(0) if multimodal and text_only_serving else EMPTY_SLOT
    flags = _build_va_cli_flags(
        load_strat=load_strat, ep=ep, ep_filter=ep_filter, mm_cache=mm_cache,
        eff_kv=eff_kv, resolved=resolved, enable_replayssm=enable_replayssm,
        comp_cfg=comp_cfg, spec_cfg=spec_cfg, add_cfg=add_cfg, rules=rules,
    )
    coll_guidance, isa_guidance = _collective_and_isa_guidance(hw, tp=tp, ep=ep, pp=pp)
    return VaServingRules(
        canonical_model=key, hw_family=hw, effective_kv_cache_dtype=eff_kv,
        is_hybrid_recurrent=hybrid, is_multimodal=multimodal,
        speculative_enabled=bool(spec_cfg), resolved_speculative=resolved,
        speculative_config=spec_cfg, prefill_speculative_config=p_spec_cfg,
        decode_speculative_config=d_spec_cfg, compilation_config=comp_cfg,
        stack_extra_config=add_cfg, safetensors_load_strategy=load_strat,
        enable_ep_weight_filter=ep_filter, mm_processor_cache_gb=mm_cache,
        cli_flags=flags, cli_command_snippet=" \\\n  ".join(flags),
        collective_guidance=coll_guidance, hw_isa_guidance=isa_guidance,
        rules_applied=tuple(rules), warnings=tuple(dict.fromkeys(warnings, True)),
    )


def serving_rules_summary(
    model_name: str, *, hw_family: str, tp: int, dp: int, ep: int, pp: int,
    target_kv_dtype: str, proposals: int, max_num_seqs: int,
) -> JsonObject:
    rules = build_va_serving_rules(
        model_name, hw_family=hw_family, tp=tp, dp=dp, ep=ep, pp=pp,
        target_kv_dtype=target_kv_dtype, enable_speculative=proposals > 0,
        num_speculative_tokens=Slot.of(proposals) if proposals > 0 else EMPTY_SLOT,
        max_num_seqs=max_num_seqs,
    )
    draft = rules.resolved_speculative
    return {
        "effective_kv_cache_dtype": rules.effective_kv_cache_dtype,
        "speculative_enabled": rules.speculative_enabled,
        "speculative_method": draft.value.method if draft.present else "",
        "draft_model": draft.value.draft_model if draft.present else "",
        "draft_tp": (draft.value.draft_tensor_parallel_size.value if draft.value.draft_tensor_parallel_size.present else JsonNull.NULL) if draft.present else JsonNull.NULL,
        "capture_sizes": rules.compilation_config["cudagraph_capture_sizes"],
        "hw_isa_guidance": rules.hw_isa_guidance,
    }


__all__ = [
    "A2_GDN_STRIDED_RECURRENT_MIN_VERIFY_TOKENS",
    "A2_MAX_INTRA_NODE_TP",
    "A3_DUAL_DIE_NODE_RANKS",
    "ASCEND_FIA_MAX_DECODE_TOKENS",
    "DEFAULT_CAPTURE_BATCH_TIERS",
    "DEFAULT_MAX_NUM_SEQS",
    "DEFAULT_PIECEWISE_TOKEN_TIERS",
    "EP_WEIGHT_FILTER_MIN_EP",
    "FULL_GRAPH_CUDAGRAPH_MODES",
    "MAX_SPECULATIVE_TOKENS",
    "NONCAUSAL_BLOCK_DRAFT_METHODS",
    "SERIAL_DRAFT_METHODS",
    "SPECULATIVE_COMPANIONS",
    "SUPPORTED_SPECULATIVE_METHODS",
    "ZERO_NEURAL_DRAFT_METHODS",
    "RecoverSsmEligibility",
    "RecoverSsmPolicy",
    "ResolvedSpeculativeCompanion",
    "SpeculativeCompanion",
    "VaServingRules",
    "attach_speculative_companion",
    "build_capture_bucket_rule",
    "build_pd_spec_configs",
    "build_post_accept_commits",
    "build_va_serving_rules",
    "clamp_fia_speculative_tokens",
    "compute_aclgraph_capture_sizes",
    "draft_invocation_count_for_method",
    "MtpLMHeadAllGather",
    "mtp_lm_head_allgather",
    "is_hybrid_recurrent_model",
    "is_multimodal_model",
    "list_speculative_companions",
    "normalize_capture_mode",
    "resolve_recover_ssm_policy",
    "resolve_speculative_companion",
    "validate_aclgraph_capture_sizes",
    "validate_dcp_for_speculative",
    "validate_fia_speculative_tokens",
    "validate_recover_ssm_eligibility",
]
