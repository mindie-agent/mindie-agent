# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Built-in Diffusion / DiT ``RuntimeStackAdapter`` (``diffusion-native``).

[Role] Implement the built-in ``diffusion-native`` stack plugin for Diffusion
  and DiT workloads (``supported_domains=("diffusion",)``,
  ``work_unit="denoise_timestep"``), declaring denoise timesteps (with optional
  step-cache skipping), latent patches, CFG branches, and optional text-encoder
  and VAE-decode phases while declaring operator bindings.
[Invariants] NEVER fabricates LLM KV-Cache, Indexer cache, or recurrent state
  (all three cache ABI tuples are strictly empty). Rejects LLM phases
  (``prefill``/``decode``/``mixed``) and validates every emitted recipe binding
  against ``_CUSTOM_OPS``. Never imports ``export/``, ``compose/``,
  or ``stacks.registry``.
[Timeouts & Locks] Bounded read of sibling ``manifest.json`` (< 50 MiB); pure
  in-memory planning thereafter; no locks.
[Side-Effect Policy] Read-only over local manifest and immutable L0 contracts;
  zero filesystem writes or device context initialization.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.case import ProviderPackageDeclaration
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    project_json,
    wire_array,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import KernelReadiness, TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import DAV_2201_PRESET, DAV_3510_PRESET
from mindie_agent.sim.schema.stack import (
    CaptureBucketRule,
    CaptureMode,
    FrameworkRewriteKind,
    IterationDecision,
    IterationSchedulerState,
    LaunchConfigCodec,
    RecipeLoweringBinding,
    ResolvedStackOptions,
    RewriteTrack,
    RuntimeQuantPlan,
    SchedulerDone,
    SchedulingContract,
    StackCapabilitySpec,
    StackLoweringPlan,
    StackPairs,
    StackTrack,
    StackValue,
    StarsSubmitPolicy,
    WaitForEvent,
    WorkUnitKind,
    resolve_checkpoint_tensor_abi,
)
from mindie_agent.sim.schema.subgraphs import StateSlotRef, validate_kind
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..protocol import (
    load_builtin_manifest,
    manifest_capabilities,
    native_float_dtype,
    positive_option_int,
    ready_requests_by_priority,
    resolve_stack_tensor_quant,
    stack_integer,
    stack_layer_plans,
)

DIT_DENOISE_SUBGRAPH_KIND = validate_kind("dit_denoise_block")


def stateless_dit_state_slot(layer_index: int) -> StateSlotRef:
    """Return the zero-state ``StateSlotRef`` for one stateless DiT denoising block."""
    idx = _nonneg_int(layer_index, "diffusion_state_slot_layer_invalid")
    return StateSlotRef(
        slot_id=f"diffusion.l{idx}.stateless_dit",
        kind="stateless_dit",
        scope="diffusion",
        native_layer=idx,
        cache_producer_key="",
        state_action="none",
        rollback_depth=0,
    )

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "diffusion_native.json"
DEFAULT_DENOISE_TIMESTEPS = 50
DEFAULT_LATENT_PATCHES = 4096
DEFAULT_CFG_BRANCHES = 2
DEFAULT_TEXT_ENCODE_TOKENS = 256
DEFAULT_SPARSE_BLOCK_SIZE = 128
DEFAULT_SPARSITY_RATIO = 0.0
DEFAULT_STARS_FIFO_LANES = 2
DEFAULT_STARS_QUEUE_DEPTH = 8
MX_BLOCK_ELEMENTS = 32
FP8_BLOCK_ELEMENTS = 128
INT4_GROUP_ELEMENTS = 128
FP32_SCALE_BYTES = 4
FP16_SCALE_BYTES = 2
E8M0_SCALE_BYTES = 1

_SPARSE_ATTENTION_OPS = frozenset({"rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"})
_DIT_LAYER_ROLES: tuple[str, ...] = (
    "attn.qkv_proj",
    "attn.o_proj",
    "ffn.fc1",
    "ffn.fc2",
    "adaln.modulation",
)
_LLM_ONLY_OPTION_KEYS = frozenset({
    "kv_cache_dtype",
    "kv_block_size",
    "speculative_k",
    "enable_prefix_caching",
    "chunked_prefill",
})


def _pos_int(value: JsonValue, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _nonneg_int(value: JsonValue, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


_CUSTOM_OPS = frozenset({
    "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa", "adalayernorm", "norm_rope_concat",
    "laurel", "quant_four_over_six_a5", "eagle_ffn",
})
_CUSTOM_OP_SELECTORS = _CUSTOM_OPS | frozenset(f"mindie_sd_{name}" for name in _CUSTOM_OPS) | {
    "indexed_attention", "gqa_attention", "rmsnorm", "add_rmsnorm", "elementwise", "quantize", "gemm", "ffn",
}
_CUSTOM_OP_OPTIONS = {"op_name", "soc_family", "sparsity_ratio", "low_rank", "block_size", "kv_dtype"}


_CustomOps = tuple[tuple[str, StackPairs], ...]


def _wire_pairs(raw: JsonValue, code: str) -> tuple[tuple[str, JsonValue], ...]:
    if isinstance(raw, dict):
        return tuple(raw.items())
    pairs: list[tuple[str, JsonValue]] = []
    for pair in wire_array(raw, code):
        if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
            raise ModelingError(code)
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


def _normalize_custom_ops(raw: StackValue) -> _CustomOps:
    """Validate diffusion caller selectors and their supported option names."""
    value = project_json(raw)
    if is_wire_null(value) or not value:
        return ()
    entries = _wire_pairs(value, "diffusion_custom_op_entries_invalid")
    normalized: list[tuple[str, StackPairs]] = []
    seen: set[str] = set()
    for selector_raw, opts_raw in entries:
        selector = selector_raw.strip()
        if not selector or selector in seen:
            raise ModelingError(f"diffusion_custom_op_selector_invalid:{selector_raw!r}")
        opts_dict = dict(_wire_pairs(opts_raw, f"diffusion_custom_op_options_invalid:{selector}"))
        op_name = opts_dict.get("op_name", JsonNull.NULL)
        if not is_wire_null(op_name):
            clean = str(op_name).strip().lower().removeprefix("mindie_sd_")
            if clean not in _CUSTOM_OPS:
                raise ModelingError(f"diffusion_custom_op_unknown:{op_name!r}")
            opts_dict["op_name"] = clean
        elif selector.lower().removeprefix("mindie_sd_") not in _CUSTOM_OPS:
            raise ModelingError(f"diffusion_custom_op_requires_op_name:{selector}")
        if selector not in _CUSTOM_OP_SELECTORS:
            raise ModelingError(f"implementation_selector_mismatch:{selector}:mindie_sd_custom_ops")
        unknown = opts_dict.keys() - _CUSTOM_OP_OPTIONS
        if unknown:
            raise ModelingError(f"implementation_options_unknown:{selector}:" + ",".join(sorted(unknown)))
        seen.add(selector)
        normalized.append((selector, tuple(sorted(opts_dict.items()))))

    def by_selector(entry: tuple[str, StackPairs]) -> str:
        return entry[0]

    return tuple(sorted(normalized, key=by_selector))


def _validate_custom_ops_for_hardware(
    custom_ops: _CustomOps,
    hardware: Hardware,
    *,
    track: StackTrack,
) -> None:
    if track == "target" or not _is_a5_hardware(hardware):
        return
    for selector, opt_pairs in custom_ops:
        opts_dict = dict(opt_pairs)
        op_short = str(opts_dict.get("op_name") or selector).strip().lower().removeprefix("mindie_sd_")
        if op_short in _A5_UNSUPPORTED_SPARSE_OPS:
            raise ModelingError(
                f"diffusion_sparse_attention_op_unsupported_on_hardware:a5:{op_short}"
            )


DiffusionPhase = Literal["text_encode", "denoise_step", "vae_decode"]


@dataclass(frozen=True, slots=True)
class DiffusionStage:
    phase: DiffusionPhase
    first_step: int
    stop_step: int
    tokens: int
    weight_scope: str
    weight_prefix: str

    def to_tuple(self) -> tuple[DiffusionPhase, int, int, int, str, str]:
        return self.phase, self.first_step, self.stop_step, self.tokens, self.weight_scope, self.weight_prefix


@dataclass(frozen=True, slots=True)
class _DiffusionWorkloadFields:

    denoise_timesteps: int = DEFAULT_DENOISE_TIMESTEPS
    effective_denoise_timesteps: int = DEFAULT_DENOISE_TIMESTEPS
    latent_patches: int = DEFAULT_LATENT_PATCHES
    cfg_branches: int = DEFAULT_CFG_BRANCHES
    include_text_encode: bool = False
    include_vae_decode: bool = False
    text_encode_tokens: int = DEFAULT_TEXT_ENCODE_TOKENS
    sparse_attention_op: str = "rainfusion"
    sparsity_ratio: float = DEFAULT_SPARSITY_RATIO
    block_size: int = DEFAULT_SPARSE_BLOCK_SIZE
    laurel_low_rank: int = 0
    step_cache_warmup: int = 0
    step_cache_interval: int = 1
    step_cache_hit_ratio: Slot[float] = EMPTY_SLOT
    custom_ops: _CustomOps = ()
    kv_dtype: Slot[str] = EMPTY_SLOT
    #: Number of high-noise steps before the first low-noise step (zero-based).
    wan22_weight_switch_step: Slot[int] = EMPTY_SLOT
    high_noise_weight_prefix: str = "transformer.transformer_blocks"
    low_noise_weight_prefix: str = "transformer_2.transformer_blocks"


class DiffusionWorkloadConfig(_DiffusionWorkloadFields):
    """Explicit diffusion and DiT work-unit configuration."""

    __slots__ = ()

    def __init__(
        self,
        denoise_timesteps: int = DEFAULT_DENOISE_TIMESTEPS,
        effective_denoise_timesteps: int = DEFAULT_DENOISE_TIMESTEPS,
        latent_patches: int = DEFAULT_LATENT_PATCHES,
        cfg_branches: int = DEFAULT_CFG_BRANCHES,
        include_text_encode: bool = False,
        include_vae_decode: bool = False,
        text_encode_tokens: int = DEFAULT_TEXT_ENCODE_TOKENS,
        sparse_attention_op: str = "rainfusion",
        sparsity_ratio: float = DEFAULT_SPARSITY_RATIO,
        block_size: int = DEFAULT_SPARSE_BLOCK_SIZE,
        laurel_low_rank: int = 0,
        step_cache_warmup: int = 0,
        step_cache_interval: int = 1,
        step_cache_hit_ratio: Slot[float] = EMPTY_SLOT,
        custom_ops: _CustomOps = (),
        kv_dtype: Slot[str] = EMPTY_SLOT,
        wan22_weight_switch_step: Slot[int] = EMPTY_SLOT,
        high_noise_weight_prefix: str = "transformer.transformer_blocks",
        low_noise_weight_prefix: str = "transformer_2.transformer_blocks",
    ) -> None:
        steps = _pos_int(denoise_timesteps, "diffusion_denoise_timesteps_invalid")
        eff_steps = _pos_int(effective_denoise_timesteps, "diffusion_effective_timesteps_invalid")
        if eff_steps > steps:
            raise ModelingError(f"diffusion_effective_steps_exceed_total:{eff_steps}>{steps}")
        patches = _pos_int(latent_patches, "diffusion_latent_patches_invalid")
        cfg = _pos_int(cfg_branches, "diffusion_cfg_branches_invalid")
        text_toks = _pos_int(text_encode_tokens, "diffusion_text_tokens_invalid")
        block = _pos_int(block_size, "diffusion_sparse_block_size_invalid")
        laurel = _nonneg_int(laurel_low_rank, "diffusion_laurel_rank_invalid")
        warmup = _nonneg_int(step_cache_warmup, "diffusion_cache_warmup_invalid")
        interval = _pos_int(step_cache_interval, "diffusion_cache_interval_invalid")
        if isinstance(sparsity_ratio, bool):
            raise ModelingError(f"diffusion_sparsity_ratio_invalid:{sparsity_ratio!r}")
        ratio = float(sparsity_ratio)
        if not math.isfinite(ratio) or ratio < 0.0 or ratio >= 1.0:
            raise ModelingError(f"diffusion_sparsity_ratio_invalid:{ratio!r}")
        op_short = str(sparse_attention_op or "").strip().lower().removeprefix("mindie_sd_")
        if op_short and op_short not in _SPARSE_ATTENTION_OPS:
            raise ModelingError(f"diffusion_sparse_attention_op_unknown:{sparse_attention_op!r}")
        custom_ops = _normalize_custom_ops(project_json(custom_ops))
        dtype = kv_dtype.value.strip().lower() if kv_dtype.present else ""
        high, low = high_noise_weight_prefix, low_noise_weight_prefix
        if wan22_weight_switch_step.present:
            switch_step = positive_option_int(wan22_weight_switch_step.value, "diffusion_weight_switch_step_invalid")
            if switch_step >= steps:
                raise ModelingError(f"diffusion_weight_switch_step_out_of_range:{switch_step}>={steps}")
            prefixes = (high_noise_weight_prefix, low_noise_weight_prefix)
            if any(not isinstance(prefix, str) or not prefix.strip(". ") for prefix in prefixes):
                raise ModelingError("diffusion_weight_prefix_required")
            high, low = (prefix.strip().rstrip(".") for prefix in prefixes)
            if high == low:
                raise ModelingError("diffusion_weight_prefixes_must_differ")
        super().__init__(
            denoise_timesteps=steps,
            effective_denoise_timesteps=eff_steps,
            latent_patches=patches,
            cfg_branches=cfg,
            include_text_encode=include_text_encode,
            include_vae_decode=include_vae_decode,
            text_encode_tokens=text_toks,
            sparse_attention_op=op_short,
            sparsity_ratio=ratio,
            block_size=block,
            laurel_low_rank=laurel,
            step_cache_warmup=warmup,
            step_cache_interval=interval,
            step_cache_hit_ratio=step_cache_hit_ratio,
            custom_ops=custom_ops,
            kv_dtype=Slot.of(dtype) if dtype else EMPTY_SLOT,
            wan22_weight_switch_step=wan22_weight_switch_step,
            high_noise_weight_prefix=high,
            low_noise_weight_prefix=low,
        )

    @property
    def tokens_per_denoise_step(self) -> int:
        return self.latent_patches * self.cfg_branches

    @property
    def stages(self) -> tuple[DiffusionStage, ...]:
        stages = []
        if self.include_text_encode:
            stages.append(DiffusionStage("text_encode", 0, 1, self.text_encode_tokens, "text_encoder", "text_encoder"))
        tokens = self.tokens_per_denoise_step
        switch = self.wan22_weight_switch_step
        if not switch.present:
            stages.append(DiffusionStage("denoise_step", 0, self.denoise_timesteps, tokens, "target", "transformer_blocks"))
        else:
            stages.extend((
                DiffusionStage("denoise_step", 0, switch.value, tokens, "high_noise", self.high_noise_weight_prefix),
                DiffusionStage("denoise_step", switch.value, self.denoise_timesteps, tokens, "low_noise", self.low_noise_weight_prefix),
            ))
        if self.include_vae_decode:
            stages.append(DiffusionStage("vae_decode", 0, 1, self.latent_patches, "vae", "vae"))
        return tuple(stages)

    @property
    def active_phases(self) -> tuple[DiffusionPhase, ...]:
        return tuple(dict.fromkeys((stage.phase for stage in self.stages), False))

    @classmethod
    def from_options(cls, requested: Mapping[str, JsonValue]) -> DiffusionWorkloadConfig:
        steps = _pos_int(requested.get("denoise_timesteps", DEFAULT_DENOISE_TIMESTEPS), "diffusion_denoise_timesteps_invalid")
        cache_interval = _pos_int(requested.get("step_cache_interval", 1), "diffusion_cache_interval_invalid")
        hit_input = requested.get("step_cache_hit_ratio", JsonNull.NULL)
        cache_hit = EMPTY_SLOT if is_wire_null(hit_input) else Slot.of(wire_number(hit_input, "diffusion_step_cache_hit_ratio_invalid"))
        warmup = _nonneg_int(requested.get("step_cache_warmup", 0), "diffusion_cache_warmup_invalid")
        active_warmup = min(warmup, steps)
        remaining = steps - active_warmup
        if not cache_hit.present:
            eff_steps = active_warmup + math.ceil(remaining / cache_interval)
        else:
            hits = round(remaining * max(0.0, min(1.0, cache_hit.value)))
            eff_steps = max(1, steps - hits)
        kv_dtype = requested.get("kv_dtype", JsonNull.NULL)
        switch = requested.get("wan22_weight_switch_step", JsonNull.NULL)
        return cls(
            denoise_timesteps=steps,
            effective_denoise_timesteps=eff_steps,
            latent_patches=stack_integer(requested.get("latent_patches", DEFAULT_LATENT_PATCHES), "diffusion_integer_option_invalid"),
            cfg_branches=stack_integer(requested.get("cfg_branches", DEFAULT_CFG_BRANCHES), "diffusion_integer_option_invalid"),
            include_text_encode=bool(requested.get("include_text_encode", False)),
            include_vae_decode=bool(requested.get("include_vae_decode", False)),
            text_encode_tokens=stack_integer(requested.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "diffusion_integer_option_invalid"),
            sparse_attention_op=str(requested.get("sparse_attention_op", "rainfusion")),
            sparsity_ratio=wire_number(requested.get("sparsity_ratio", DEFAULT_SPARSITY_RATIO), "diffusion_number_option_invalid"),
            block_size=stack_integer(requested.get("block_size", DEFAULT_SPARSE_BLOCK_SIZE), "diffusion_integer_option_invalid"),
            laurel_low_rank=stack_integer(requested.get("laurel_low_rank", 0), "diffusion_integer_option_invalid"),
            step_cache_warmup=warmup,
            step_cache_interval=cache_interval,
            step_cache_hit_ratio=cache_hit,
            custom_ops=_normalize_custom_ops(requested.get("custom_ops", JsonNull.NULL)),
            kv_dtype=Slot.of(str(kv_dtype)) if not is_wire_null(kv_dtype) else EMPTY_SLOT,
            wan22_weight_switch_step=Slot.of(positive_option_int(switch, "diffusion_weight_switch_step_invalid")) if not is_wire_null(switch) else EMPTY_SLOT,
            high_noise_weight_prefix=str(requested.get("high_noise_weight_prefix", "transformer.transformer_blocks")),
            low_noise_weight_prefix=str(requested.get("low_noise_weight_prefix", "transformer_2.transformer_blocks")),
        )


_abi_for_diffusion_tag = resolve_checkpoint_tensor_abi
_A5_UNSUPPORTED_SPARSE_OPS = frozenset({"ada_bsa"})


def _soc_family_for_hardware(hardware: Hardware) -> Slot[str]:
    tokens = f"{hardware.arch_family} {hardware.sku} {hardware.name}"
    identity = ""
    if hardware.dies:
        die = hardware.dies[0]
        identity = die.compute_arch.preset.strip().lower()
        tokens += f" {die.arch_family} {die.sku}"
    tokens = tokens.lower()
    arch_id = identity
    if (
        arch_id in {DAV_3510_PRESET, "arch35", "a5"}
        or "3510" in arch_id
        or any(tok in tokens for tok in ("a5", "arch35", "dav_3510", "ascend950", "950"))
    ):
        return Slot.of("Ascend950")
    if any(tok in tokens for tok in ("910b", "a2")) or arch_id == "a2":
        return Slot.of("Ascend910B")
    if (
        arch_id in {DAV_2201_PRESET, "arch22", "a3"}
        or "2201" in arch_id
        or any(tok in tokens for tok in ("910_93", "9391", "9382", "9362", "a3", "arch22", "2201"))
    ):
        return Slot.of("Ascend910_93")
    return EMPTY_SLOT


def _is_a5_hardware(hardware: Hardware) -> bool:
    family = _soc_family_for_hardware(hardware)
    return family.present and family.value == "Ascend950"


def _resolve_provider_packages(
    requested: Mapping[str, JsonValue], hardware: Hardware, track: StackTrack,
) -> ProviderPackageDeclaration:
    def layer(key: str) -> Mapping[str, JsonValue]:
        if key in requested and not is_wire_null(requested[key]):
            return wire_mapping(requested[key], f"diffusion_provider_layer_invalid:{key}")
        return {}

    layers = (layer("va_env"), layer("metadata"), requested, layer("env_vars"), layer("runtime_env"))
    defaults: tuple[str, ...] = ()
    if track != "eager" and _soc_family_for_hardware(hardware).present and not any(
        "installed_providers" in record and not is_wire_null(record["installed_providers"]) for record in layers
    ):
        defaults = ("catlass", "mindie_sd")
    return ProviderPackageDeclaration.from_layers(*layers, default_providers=defaults)


def _denoise_stages(options: ResolvedStackOptions) -> tuple[DiffusionStage, ...]:
    value = next((value for name, value in reversed(options.effective_mechanisms) if name == "stages"), ())
    stages: list[DiffusionStage] = []
    for entry in wire_array(project_json(value), "diffusion_stages_invalid"):
        row = wire_array(entry, "diffusion_stage_invalid")
        if len(row) != 6:
            raise ModelingError("diffusion_stage_invalid")
        phase, first, stop, tokens, scope, prefix = row
        if phase == "denoise_step":
            stages.append(DiffusionStage(
                "denoise_step",
                stack_integer(first, "diffusion_first_step_invalid"),
                stack_integer(stop, "diffusion_stop_step_invalid"),
                stack_integer(tokens, "diffusion_stage_tokens_invalid"),
                str(scope), str(prefix),
            ))
    return tuple(stages) or DiffusionWorkloadConfig().stages


class DiffusionNativeStackAdapter:
    """Built-in Diffusion / DiT ``RuntimeStackAdapter`` bound to ``operators/diffusion/``."""

    work_unit: WorkUnitKind = "denoise_timestep"

    default_track: Slot[StackTrack] = Slot.of("shipping")

    def __init__(self, manifest: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT) -> None:
        raw = dict(manifest.value) if manifest.present else dict(load_builtin_manifest(MANIFEST_PATH, "diffusion-native"))
        self._manifest = raw
        self._capabilities = manifest_capabilities(raw)
        declared_recipes = self._capabilities.supported_recipe_ids
        known_diffusion_recipes = (
            frozenset(f"mindie_sd_{name}" for name in _CUSTOM_OPS)
            | {"mindie_sd_custom_ops"}
        )
        if not declared_recipes.issubset(known_diffusion_recipes):
            unknown = sorted(declared_recipes - known_diffusion_recipes)
            raise ModelingError(f"diffusion_native_unknown_recipes:{unknown}")

    def capabilities(self) -> StackCapabilitySpec:
        return self._capabilities

    def default_checkpoint_for(
        self, canonical_model: str, hardware: Hardware
    ) -> Slot[str]:
        del canonical_model, hardware
        return Slot()

    def resolve_options(
        self,
        model: ModelSpec,
        hardware: Hardware,
        parallel: ParallelSpec,
        *,
        role: str,
        track: StackTrack,
        requested_options: Mapping[str, JsonValue],
        field_origins: Mapping[str, str],
    ) -> ResolvedStackOptions:
        del model, parallel, field_origins
        if track not in self._capabilities.supported_tracks:
            raise ModelingError(
                f"stack_track_unsupported:stack={self._capabilities.stack_id}:track={track}"
            )
        req = dict(requested_options)
        nested = req.pop("diffusion_options", JsonNull.NULL)
        if not is_wire_null(nested):
            if not isinstance(nested, dict):
                raise ModelingError("diffusion_options_must_be_mapping")
            req = {**nested, **req}
        cfg = DiffusionWorkloadConfig.from_options(req)
        if track != "target" and _is_a5_hardware(hardware) and cfg.sparse_attention_op in _A5_UNSUPPORTED_SPARSE_OPS:
            raise ModelingError(
                f"diffusion_sparse_attention_op_unsupported_on_hardware:a5:{cfg.sparse_attention_op}"
            )
        if track != "eager":
            _validate_custom_ops_for_hardware(cfg.custom_ops, hardware, track=track)
        dispositions: list[tuple[str, str, str]] = []
        for key in sorted(req):
            if key in _LLM_ONLY_OPTION_KEYS:
                dispositions.append((key, "rejected", "diffusion_forbids_llm_kv_cache_and_speculation"))
            elif key in {"custom_ops", "kv_dtype"} and track == "eager":
                dispositions.append((key, "rejected", "diffusion_eager_track_disables_custom_ops"))
            elif key == "kv_dtype" and cfg.sparse_attention_op != "eagle_qbsa":
                dispositions.append((key, "rejected", "diffusion_kv_dtype_requires_eagle_qbsa"))
            else:
                dispositions.append((key, "accepted", "diffusion_workload_option_applied"))
        is_eager = track == "eager" or bool(req.get("enforce_eager", False))
        cap_mode: CaptureMode = "none" if is_eager else "full"
        phase = req.get("phase", "denoise_step")
        capture_tokens = {
            "denoise_step": cfg.tokens_per_denoise_step,
            "text_encode": cfg.text_encode_tokens,
            "vae_decode": cfg.latent_patches,
        }
        if not isinstance(phase, str) or phase not in capture_tokens:
            raise ModelingError(f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}")
        full_keys = () if is_eager else (capture_tokens[phase],)
        capture_rule = CaptureBucketRule(
            mode=cap_mode,
            full_keys=full_keys,
            fallback_mode="eager",
        )
        effective: dict[str, StackValue] = {
            "work_unit": self.work_unit,
            "denoise_timesteps": cfg.denoise_timesteps,
            "effective_denoise_timesteps": cfg.effective_denoise_timesteps,
            "latent_patches": cfg.latent_patches,
            "cfg_branches": cfg.cfg_branches,
            "tokens_per_denoise_step": cfg.tokens_per_denoise_step,
            "include_text_encode": cfg.include_text_encode,
            "include_vae_decode": cfg.include_vae_decode,
            "text_encode_tokens": cfg.text_encode_tokens,
            "active_phases": cfg.active_phases,
            "stages": tuple(stage.to_tuple() for stage in cfg.stages),
            "sparse_attention_op": cfg.sparse_attention_op,
            "sparsity_ratio": cfg.sparsity_ratio,
            "block_size": cfg.block_size,
            "laurel_low_rank": cfg.laurel_low_rank,
            "capture_mode": "eager" if is_eager else "full",
            "role": role,
        }
        effective.update(_resolve_provider_packages(req, hardware, track).metadata_fields())
        if track != "eager" and cfg.kv_dtype.present and cfg.sparse_attention_op == "eagle_qbsa":
            effective["kv_dtype"] = cfg.kv_dtype.value
        if track != "eager" and cfg.custom_ops:
            effective["custom_ops"] = project_json(cfg.custom_ops)
        return ResolvedStackOptions(
            stack_id=self._capabilities.stack_id,
            track=track,
            requested_mechanisms=tuple(sorted(req.items())),
            effective_mechanisms=tuple(sorted(effective.items())),
            dispositions=tuple(dispositions),
            capture_rule=Slot.of(capture_rule),
            graph_capture_mode=cap_mode,
            graph_capture_keys=full_keys,
            piecewise_capture_keys=(),
            speculative=Slot(),
            stream_policy=Slot(),
            collective_policy=(("cfg_parallel_branches", cfg.cfg_branches),),
        )

    def resolve_quant_instantiation(
        self,
        model: ModelSpec,
        checkpoint: CheckpointQuantMap,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
        *,
        role: str,
        phase: str,
    ) -> RuntimeQuantPlan:
        del hardware, parallel, role
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        native_dtype = native_float_dtype(model, checkpoint, error=f"diffusion_native_float_dtype_required:{model.name}")
        port_abis: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
        dispositions: list[tuple[str, str, str]] = []
        if phase == "denoise_step":
            stages = _denoise_stages(options)
            for stage in stages:
                for plan in stack_layer_plans(model):
                    native_id = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
                    for logical_role in _DIT_LAYER_ROLES:
                        tensor_path = f"{stage.weight_prefix}.{native_id}.{logical_role}"
                        raw_tag, matched_rule = resolve_stack_tensor_quant(
                            checkpoint, tensor_path, source_native_layer_id=Slot.of(native_id),
                            probe_weight_alias=False, use_synthetic_preset=False, infer_tensor_coordinates=False,
                        )
                        abi = _abi_for_diffusion_tag(raw_tag, native_dtype, matched_rule)
                        coordinate = (stage.weight_scope, plan.index, logical_role)
                        port_abis.append((coordinate, abi))
                        if stage.weight_scope == "high_noise":
                            # Keep the baseline lookup for callers that consume the first denoiser.
                            port_abis.append((("target", plan.index, logical_role), abi))
                        dispositions.append((tensor_path, raw_tag, "diffusion_checkpoint_precision_honored"))
        else:
            component = "text_encoder" if phase == "text_encode" else "vae"
            for rule in checkpoint.rules:
                if rule.pattern.startswith(f"{component}."):
                    abi = _abi_for_diffusion_tag(rule.raw_tag, native_dtype, Slot.of(rule))
                    port_abis.append(((component, 0, rule.pattern), abi))
                    dispositions.append((rule.pattern, rule.raw_tag, "diffusion_checkpoint_precision_honored"))
        for rule in checkpoint.rules:
            _abi_for_diffusion_tag(rule.raw_tag, native_dtype, Slot.of(rule))
        for exc in checkpoint.layer_exceptions:
            _abi_for_diffusion_tag(exc.raw_tag, native_dtype)
        if checkpoint.cache_rule.kv_tag:
            dispositions.append((
                "cache_rule.kv_tag",
                checkpoint.cache_rule.kv_tag,
                "ignored_diffusion_has_no_llm_kv_cache",
            ))
        return RuntimeQuantPlan(
            checkpoint_digest=checkpoint.digest(),
            stack_id=self._capabilities.stack_id,
            port_abis=tuple(port_abis),
            packed_groups=(),
            kv_cache_abi=(),
            index_cache_abi=(),
            recurrent_state_abi=(),
            prepared_weights=(),
            dispositions=tuple(dispositions),
            provenance=checkpoint.provenance.origin,
        )

    def select_lowering_plan(
        self,
        model: ModelSpec,
        quant_plan: RuntimeQuantPlan,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
    ) -> StackLoweringPlan:
        del model, parallel
        eff = dict(options.effective_mechanisms)
        bindings: list[RecipeLoweringBinding] = []
        if options.track != "eager":
            hw_soc = _soc_family_for_hardware(hardware)
            bindings.extend((
                RecipeLoweringBinding(selector="adalayernorm", recipe_id="mindie_sd_adalayernorm"),
                RecipeLoweringBinding(selector="norm_rope_concat", recipe_id="mindie_sd_norm_rope_concat"),
                RecipeLoweringBinding(selector="eagle_ffn", recipe_id="mindie_sd_eagle_ffn"),
            ))
            sparse_op = str(eff.get("sparse_attention_op", "") or "").strip().lower()
            if (
                options.track != "target"
                and _is_a5_hardware(hardware)
                and sparse_op in _A5_UNSUPPORTED_SPARSE_OPS
            ):
                raise ModelingError(
                    f"diffusion_sparse_attention_op_unsupported_on_hardware:a5:{sparse_op}"
                )
            if sparse_op and sparse_op in _CUSTOM_OPS:
                sparse_opts: list[tuple[str, StackValue]] = [
                    ("sparsity_ratio", wire_number(project_json(eff.get("sparsity_ratio", DEFAULT_SPARSITY_RATIO)), "diffusion_sparsity_ratio_invalid")),
                    ("block_size", stack_integer(eff.get("block_size", DEFAULT_SPARSE_BLOCK_SIZE), "diffusion_sparse_block_size_invalid")),
                ]
                if sparse_op == "eagle_qbsa" and eff.get("kv_dtype") is not None:
                    sparse_opts.append(("kv_dtype", str(eff["kv_dtype"])))
                bindings.append(RecipeLoweringBinding(
                    selector=sparse_op,
                    recipe_id=f"mindie_sd_{sparse_op}",
                    options=tuple(sparse_opts),
                ))
            laurel_rank = stack_integer(eff.get("laurel_low_rank", 0) or 0, "diffusion_laurel_rank_invalid")
            if laurel_rank > 0:
                bindings.append(RecipeLoweringBinding(
                    selector="laurel", recipe_id="mindie_sd_laurel", options=(("low_rank", laurel_rank),),
                ))
            uses_mxfp4 = any(abi.linear_method == "mx_fp4" for _, abi in quant_plan.port_abis)
            if uses_mxfp4 and _is_a5_hardware(hardware):
                bindings.append(RecipeLoweringBinding(
                    selector="quant_four_over_six_a5", recipe_id="mindie_sd_quant_four_over_six_a5",
                ))
            custom_ops = _normalize_custom_ops(eff.get("custom_ops", JsonNull.NULL))
            _validate_custom_ops_for_hardware(custom_ops, hardware, track=options.track)
            if custom_ops:
                binding_idx = {b.selector: idx for idx, b in enumerate(bindings)}
                for selector, opt_pairs in custom_ops:
                    merged_opts: dict[str, StackValue] = (
                        dict(bindings[binding_idx[selector]].options)
                        if selector in binding_idx
                        else {}
                    )
                    merged_opts.update(opt_pairs)
                    if hw_soc.present and "soc_family" not in merged_opts:
                        merged_opts["soc_family"] = hw_soc.value
                    entry = RecipeLoweringBinding(
                        selector=selector,
                        recipe_id="mindie_sd_custom_ops",
                        options=tuple(sorted(merged_opts.items())),
                    )
                    if selector in binding_idx:
                        bindings[binding_idx[selector]] = entry
                    else:
                        binding_idx[selector] = len(bindings)
                        bindings.append(entry)
        if options.track == "eager":
            allowed_tracks: tuple[RewriteTrack, ...] = ()
            allowed_classes: frozenset[KernelReadiness] = frozenset({"shipping"})
            allowed_fw: tuple[FrameworkRewriteKind, ...] = ()
        elif options.track == "target":
            allowed_tracks = ("config", "framework", "kernel_new", "kernel_tune")
            allowed_classes = frozenset({"shipping", "proposed_pr", "synthesized_target", "tiler_extension"})
            allowed_fw = ("merge_sibling_projections", "bind_shipping_op", "multistream_overlap")
        elif options.track == "proposed":
            allowed_tracks = ("config",)
            allowed_classes = frozenset({"shipping", "proposed_pr"})
            allowed_fw = ()
        else:
            allowed_tracks = ("config",)
            allowed_classes = frozenset({"shipping"})
            allowed_fw = ()
        scheduling = SchedulingContract(
            capture_bucket_rule=options.capture_rule,
            stars_submit_policy=(
                StarsSubmitPolicy(
                    die_id=0,
                    stream_id="main",
                    owner_kind="aic",
                    fifo_lanes=DEFAULT_STARS_FIFO_LANES,
                    queue_depth=DEFAULT_STARS_QUEUE_DEPTH,
                    replay_mode="eager" if options.graph_capture_mode == "none" else "full_graph",
                ),
            ),
            stream_overlap_policy=Slot(),
            chunked_prefill_enabled=False,
            speculative_proposal_count=0,
            draft_invocation_count=0,
        )
        return StackLoweringPlan(
            stack_id=self._capabilities.stack_id,
            track=options.track,
            recipe_bindings=tuple(bindings),
            lowering_passes=(),
            allowed_rewrite_classes=allowed_classes,
            allowed_rewrite_tracks=allowed_tracks,
            allowed_framework_rewrites=allowed_fw,
            scheduling=scheduling,
            binding_origins=(
                ("stack", "stack_profile"),
                (f"semantic_subgraph.{DIT_DENOISE_SUBGRAPH_KIND}", "stack_profile"),
            ),
        )

    def plan_iteration(
        self,
        model: ModelSpec,
        state: IterationSchedulerState,
        options: ResolvedStackOptions,
        *,
        phase: str,
    ) -> IterationDecision:
        del model
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        if not state.ready_request_ids:
            if state.in_flight_completions:
                next_ms = min(ts for _, ts in state.in_flight_completions)
                return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
            return SchedulerDone(completed_requests=len(state.request_progress))
        eff = dict(options.effective_mechanisms)
        if phase == "denoise_step":
            q_len = stack_integer(eff.get("tokens_per_denoise_step", DEFAULT_LATENT_PATCHES * DEFAULT_CFG_BRANCHES), "diffusion_iteration_geometry_invalid")
            exec_mode = "denoise_timestep"
        elif phase == "text_encode":
            q_len = stack_integer(eff.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "diffusion_iteration_geometry_invalid")
            exec_mode = "text_encode"
        else:
            q_len = stack_integer(eff.get("latent_patches", DEFAULT_LATENT_PATCHES), "diffusion_iteration_geometry_invalid")
            exec_mode = "vae_decode"
        priorities = dict(state.request_priorities)
        ordered = ready_requests_by_priority(state)
        budget = state.max_num_batched_tokens
        used_tokens = 0
        views: list[RequestView] = []
        stages = _denoise_stages(options) if phase == "denoise_step" else ()
        completed_steps = {rid: step for rid, step, _ in state.request_progress}
        selected_scope = None
        for rid in ordered:
            if len(views) >= state.max_num_seqs:
                break
            if used_tokens + q_len > budget:
                continue
            step = completed_steps.get(rid, 0)
            if stages:
                stage = next((stage for stage in stages if stage.first_step <= step < stage.stop_step), None)
                if stage is None:
                    if len(stages) > 1:
                        raise ModelingError(f"diffusion_denoise_step_out_of_range:{rid}:{step}")
                elif len(stages) > 1:
                    if selected_scope is not None and stage.weight_scope != selected_scope:
                        continue
                    selected_scope = stage.weight_scope
            views.append(
                RequestView.create(
                    request_id=rid,
                    q_len=q_len,
                    context=0,
                    samples=False,
                    phase=phase,
                    semantic_phase=phase,
                    execution_mode=f"{exec_mode}.{selected_scope}" if selected_scope else exec_mode,
                    priority=priorities.get(rid, 0),
                    draft_verify=False,
                    draft_prepare=False,
                )
            )
            used_tokens += q_len
        if not views:
            if state.in_flight_completions:
                next_ms = min(ts for _, ts in state.in_flight_completions)
                return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
            raise ModelingError(
                f"iteration_step_exceeds_token_budget:stack={self._capabilities.stack_id}:phase={phase}:required={q_len}:budget={budget}"
            )
        return IterationPlan(
            requests=tuple(views),
            reason="scheduled_diffusion",
            all_request_ids=state.ready_request_ids,
        )

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]:
        return Slot()


__all__ = [
    "DIT_DENOISE_SUBGRAPH_KIND",
    "DiffusionNativeStackAdapter",
    "DiffusionStage",
    "DiffusionWorkloadConfig",
    "MANIFEST_PATH",
    "stateless_dit_state_slot",
]
