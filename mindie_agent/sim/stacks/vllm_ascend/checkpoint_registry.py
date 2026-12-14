# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure declarative checkpoint repository & HF weight-key prefix metadata tables.

[Role] Hold static, data-only checkpoint repository IDs, alias normalization
  for CLI/launch-script checkpoint lookup, and HF/ModelSlim weight-key prefix
  rewrite tables for ``vllm-ascend`` so executable runtime/quant/adapter modules
  remain 100% ``AG014 = 0`` (zero per-model-name executable routing).
[Invariants] Strictly declarative metadata + pure string lookup helpers. Never
  performs cross-generation hardware fallback (``a5 -> a3 -> a2``), never routes
  operator lowering or collective policy by model name, and never imports from
  ``mindie_sim.export`` or ``mindie_sim.compose`` (AG010).
[Timeouts & Locks] Pure in-memory dictionary lookup; no I/O or locks.
[Side-Effect Policy] Read-only over immutable module tables; zero mutation.
"""
from __future__ import annotations

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.npu_checkpoints import DEFAULT_NPU_CHECKPOINTS, normalize_model_key
from mindie_agent.sim.ir.total_values import LookupResult
from mindie_agent.sim.schema.model import ModelSpec

_DIFFUSION_TOKENS = ("dit", "unet", "diffusion", "hunyuan_video", "wan2", "flux", "sdxl", "sd3")
_VALID_ASCEND_HW = frozenset({"a2", "a3", "a5"})

_REQUIRED_CHECKPOINT_TRACKS = {
    "qwen4-35b-a3b": StackReleasePin.ASCEND_QWEN4_PREVIEW,
}

_CHECKPOINTS_BY_MODEL_HW = {
    key: checkpoint.repo_id
    for key, checkpoint in DEFAULT_NPU_CHECKPOINTS.items()
    if not any(token in key[0] for token in _DIFFUSION_TOKENS)
}

DEFAULT_CHECKPOINTS_BY_MODEL_HW = {
    key: repo for key, repo in _CHECKPOINTS_BY_MODEL_HW.items() if key[0] not in _REQUIRED_CHECKPOINT_TRACKS
}

#: Verbatim upstream ``modelslim_config.py`` HF weight-key prefix rewrite tables.
QUANT_MODEL_PREFIX_MAPPINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "qwen3_vl": (("model.language_model.", "model."),),
    "qwen3_vl_moe": (("model.language_model.", "model."),),
    "qwen3_5": (("model.language_model.", "model."),),
    "qwen3_5_moe": (("model.language_model.", "model."),),
    "qwen3_5_text": (("model.language_model.", "model."),),
    "qwen3_5_moe_text": (("model.language_model.", "model."),),
    "qwen4_exp": (("model.language_model.", "model."),),
    "qwen4_exp_text": (("model.language_model.", "model."),),
    "kimi_k25": (("language_model.model.", "model."),),
    "kimi_k3": (("language_model.model.", "model."), ("model.language_model.", "model.")),
    "kimi_k31": (("language_model.model.", "model."), ("model.language_model.", "model.")),
    "glm5_next": (("model.language_model.", "model."),),
    "glm5_next_text": (("model.language_model.", "model."),),
}

#: Verbatim upstream ``modelslim_config.py`` HF weight-key substring rewrite tables.
QUANT_MODEL_SUBSTR_MAPPINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "qwen3_5": ((".mlp.shared_expert.", ".mlp.shared_experts."),),
    "qwen3_5_moe": ((".mlp.shared_expert.", ".mlp.shared_experts."),),
    "qwen4_exp": ((".mlp.shared_expert.", ".mlp.shared_experts."),),
    "qwen4_exp_text": ((".mlp.shared_expert.", ".mlp.shared_experts."),),
}

#: Universal HF VLM / MoE wrapper key aliases applied structurally without model_type dispatch.
UNIVERSAL_CHECKPOINT_PREFIX_REWRITES: tuple[tuple[str, str], ...] = (
    ("model.language_model.", "model."),
    ("language_model.model.", "model."),
)
UNIVERSAL_CHECKPOINT_SUBSTR_REWRITES: tuple[tuple[str, str], ...] = (
    (".mlp.shared_expert.", ".mlp.shared_experts."),
)


def normalize_checkpoint_model_key(model_or_name: ModelSpec | str) -> str:
    """Normalize a model name, alias, or HF repo slug for pure checkpoint-repo lookup."""
    raw = model_or_name.name if isinstance(model_or_name, ModelSpec) else str(model_or_name or "")
    return normalize_model_key(raw)


def lookup_default_checkpoint_repo(
    canonical_model: str, hw_family: str, *, release: StackReleasePin = StackReleasePin.ASCEND_V0340RC1,
) -> LookupResult[str]:
    """Look up a checkpoint for the exact hardware family and required release track."""
    canon = normalize_checkpoint_model_key(canonical_model)
    hw = str(hw_family or "").strip().lower()
    required_track = _REQUIRED_CHECKPOINT_TRACKS.get(canon)
    if hw not in _VALID_ASCEND_HW or (required_track is not None and release != required_track):
        return LookupResult.miss()
    repo = _CHECKPOINTS_BY_MODEL_HW.get((canon, hw))
    return LookupResult.hit(repo) if repo is not None else LookupResult.miss()


def recorded_companion_repo(model_ref: str, recorded_draft: str, candidates: tuple[str, ...]) -> str:
    """Match an archived checkpoint locator to an exact companion repository or observed alias."""
    slug = recorded_draft.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].casefold()
    slug = {
        ("qwen3.5-27b", "qwen35_27b_bf16_dflash"): "qwen3.5-27b-dflash",
        ("qwen3.8-27b", "qwen38_27b_bf16_dflash2"): "qwen3.8-27b-dflash2",
    }.get((model_ref, slug), slug)
    hits = [repo for repo in candidates if repo and (
        repo.casefold() == recorded_draft.casefold() or repo.rsplit("/", 1)[-1].casefold() == slug
    )]
    return hits[0] if len(hits) == 1 else recorded_draft


def expand_checkpoint_tensor_paths(tensor_path: str, model_type: str = "") -> tuple[str, ...]:
    """Expand an HF/ModelSlim weight key across VLM/MoE prefix and shared-expert spellings."""
    base = str(tensor_path or "").strip()
    if not base:
        return ()
    mtype = str(model_type or "").strip().lower()
    prefix_pairs = list(UNIVERSAL_CHECKPOINT_PREFIX_REWRITES)
    if mtype and mtype in QUANT_MODEL_PREFIX_MAPPINGS:
        prefix_pairs.extend(QUANT_MODEL_PREFIX_MAPPINGS[mtype])
    substr_pairs = list(UNIVERSAL_CHECKPOINT_SUBSTR_REWRITES)
    if mtype and mtype in QUANT_MODEL_SUBSTR_MAPPINGS:
        substr_pairs.extend(QUANT_MODEL_SUBSTR_MAPPINGS[mtype])

    candidates: list[str] = [base]
    for src_prefix, dst_prefix in dict.fromkeys(prefix_pairs, False):
        if base.startswith(src_prefix):
            candidates.append(dst_prefix + base[len(src_prefix):])
        if base.startswith(dst_prefix):
            candidates.append(src_prefix + base[len(dst_prefix):])

    expanded: list[str] = []
    for cand in candidates:
        expanded.append(cand)
        for src_sub, dst_sub in dict.fromkeys(substr_pairs, False):
            if src_sub in cand:
                expanded.append(cand.replace(src_sub, dst_sub))
            if dst_sub in cand:
                expanded.append(cand.replace(dst_sub, src_sub))

    with_unweighted: list[str] = []
    for cand in expanded:
        with_unweighted.append(cand)
        if cand.endswith(".weight"):
            with_unweighted.append(cand[: -len(".weight")])
    return tuple(dict.fromkeys(with_unweighted, False))


#: Declarative upstream ``vllm-ascend @ 0c99d3fc`` wire-protocol eligibility sets.
DENSE_FLASHCOMM1_MODEL_TYPES: frozenset[str] = frozenset({"qwen3_5_text"})
QWEN4_EXP_MODEL_NAMES: frozenset[str] = frozenset({"qwen3.8-flash-next", "qwen4_exp"})
QWEN4_EXP_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_exp", "qwen4_exp_text"})
QWEN4_EXP_ARCHITECTURES: frozenset[str] = frozenset({
    "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
})
EXPERT_OFFLOAD_DSPARK_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v4"})
EXPERT_OFFLOAD_DSPARK_ARCHITECTURES: tuple[str, ...] = ("DSparkDraftModel",)
EXPERT_OFFLOAD_GLM_TARGET_TYPES: frozenset[str] = frozenset({"glm5_next_text"})
EXPERT_OFFLOAD_GLM_DRAFT_TYPES: frozenset[str] = frozenset({"glm5_next_mtp"})
EXPERT_OFFLOAD_GLM_DRAFT_ARCHITECTURES: tuple[str, ...] = ("Glm5NextMTPModel",)
# vLLM v0.34.0rc1 qwen3_5.py:249 and qwen3_next.py construct their
# input VocabParallelEmbedding without a module prefix. Both causal LM
# and conditional wrappers delegate to that same constructor.
RC1_UNPREFIXED_EMBEDDING_ARCHITECTURES: frozenset[str] = frozenset({
    "Qwen3NextForCausalLM",
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
})
QKV_IPROJ_TP_MODEL_TYPES: frozenset[str] = frozenset({"glm5_next", "glm5_next_text"})


__all__ = [
    "DEFAULT_CHECKPOINTS_BY_MODEL_HW",
    "DENSE_FLASHCOMM1_MODEL_TYPES",
    "EXPERT_OFFLOAD_DSPARK_ARCHITECTURES",
    "EXPERT_OFFLOAD_DSPARK_MODEL_TYPES",
    "EXPERT_OFFLOAD_GLM_DRAFT_ARCHITECTURES",
    "EXPERT_OFFLOAD_GLM_DRAFT_TYPES",
    "EXPERT_OFFLOAD_GLM_TARGET_TYPES",
    "QKV_IPROJ_TP_MODEL_TYPES",
    "QUANT_MODEL_PREFIX_MAPPINGS",
    "QUANT_MODEL_SUBSTR_MAPPINGS",
    "QWEN4_EXP_ARCHITECTURES",
    "QWEN4_EXP_MODEL_NAMES",
    "QWEN4_EXP_MODEL_TYPES",
    "RC1_UNPREFIXED_EMBEDDING_ARCHITECTURES",
    "UNIVERSAL_CHECKPOINT_PREFIX_REWRITES",
    "UNIVERSAL_CHECKPOINT_SUBSTR_REWRITES",
    "expand_checkpoint_tensor_paths",
    "lookup_default_checkpoint_repo",
    "normalize_checkpoint_model_key",
]
