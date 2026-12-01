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

from mindie_agent.sim.catalog.npu_checkpoints import DEFAULT_NPU_CHECKPOINTS, normalize_model_key
from mindie_agent.sim.schema.model import ModelSpec

_DIFFUSION_TOKENS = ("dit", "unet", "diffusion", "hunyuan_video", "wan2", "flux", "sdxl", "sd3")
_VALID_ASCEND_HW = frozenset({"a2", "a3", "a5"})

# Repository view retained for existing profile and launch callers.
DEFAULT_CHECKPOINTS_BY_MODEL_HW = {
    key: checkpoint.repo_id
    for key, checkpoint in DEFAULT_NPU_CHECKPOINTS.items()
    if not any(token in key[0] for token in _DIFFUSION_TOKENS)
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


def lookup_default_checkpoint_repo(canonical_model: str, hw_family: str) -> str | None:
    """Return exact curated checkpoint repo for ``(canonical_model, hw_family)`` or ``None``.

    Enforces strict hardware-generation isolation: zero cross-generation fallback
    (``a5 -> a3 -> a2`` is forbidden).
    """
    canon = normalize_checkpoint_model_key(canonical_model)
    if not canon or any(tok in canon for tok in _DIFFUSION_TOKENS):
        return None
    hw = str(hw_family or "").strip().lower()
    if hw not in _VALID_ASCEND_HW:
        return None
    return DEFAULT_CHECKPOINTS_BY_MODEL_HW.get((canon, hw))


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
    for src_prefix, dst_prefix in dict.fromkeys(prefix_pairs):
        if base.startswith(src_prefix):
            candidates.append(dst_prefix + base[len(src_prefix):])
        if base.startswith(dst_prefix):
            candidates.append(src_prefix + base[len(dst_prefix):])

    expanded: list[str] = []
    for cand in candidates:
        expanded.append(cand)
        for src_sub, dst_sub in dict.fromkeys(substr_pairs):
            if src_sub in cand:
                expanded.append(cand.replace(src_sub, dst_sub))
            if dst_sub in cand:
                expanded.append(cand.replace(dst_sub, src_sub))

    with_unweighted: list[str] = []
    for cand in expanded:
        with_unweighted.append(cand)
        if cand.endswith(".weight"):
            with_unweighted.append(cand[: -len(".weight")])
    return tuple(dict.fromkeys(with_unweighted))


__all__ = [
    "DEFAULT_CHECKPOINTS_BY_MODEL_HW",
    "QUANT_MODEL_PREFIX_MAPPINGS",
    "QUANT_MODEL_SUBSTR_MAPPINGS",
    "UNIVERSAL_CHECKPOINT_PREFIX_REWRITES",
    "UNIVERSAL_CHECKPOINT_SUBSTR_REWRITES",
    "expand_checkpoint_tensor_paths",
    "lookup_default_checkpoint_repo",
    "normalize_checkpoint_model_key",
]
