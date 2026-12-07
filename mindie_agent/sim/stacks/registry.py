# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified runtime-agnostic ``RuntimeStackAdapter`` registry and manifest loader.

[Role] Own dynamic plugin registration (``register_stack``, ``unregister_stack``,
  ``get_stack``, ``list_stacks``), lazy ``importlib`` discovery of installed
  adapters (including optional ``vllm-ascend`` and built-in ``ideal-target``,
  ``raw-eager``, ``diffusion-native``), domain-aware stack routing
  (``resolve_stack_for_scenario``), and custom JSON manifest loading
  (``load_manifest_stack`` / ``ManifestStackAdapter``).
[Invariants] Zero hard static dependencies on optional plugins (such as
  ``vllm-ascend``). Always resolves ``workload_domain`` and ``work_unit``
  before choosing a default stack. Diffusion/DiT NEVER falls back to an
  LLM-only stack; forcing an incompatible stack raises ``ModelingError``
  (``stack_domain_mismatch:...``). Never imports ``export/`` or ``compose/``,
  and maintains zero SCC cycles inside ``mindie_sim/stacks/``.
[Timeouts & Locks] Bounded manifest reads (< 50 MiB); re-entrant in-process
  registration lock for thread safety; zero network or subprocess I/O.
[Side-Effect Policy] Read-only over filesystem manifests; mutates only the
  in-memory registry table on explicit ``register_stack`` / ``unregister_stack``.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as replace_record
from functools import cache
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable
from uuid import uuid4

from mindie_agent.sim.feature_mechanisms import (
    MAX_MANIFEST_BYTES as MAX_MANIFEST_BYTES,
)
from mindie_agent.sim.feature_mechanisms import (
    STACK_MANIFEST_SCHEMA as STACK_MANIFEST_SCHEMA,
)
from mindie_agent.sim.feature_mechanisms import (
    SUPPORTED_STACK_MANIFEST_SCHEMAS,
    RuntimeStackProfile,
    bind_runtime_profile_registry,
    load_runtime_stack_manifest,
    read_stack_manifest,
)
from mindie_agent.sim.ir.domain_types import AbiPinBinding, KernelId, StackBindingEntry
from mindie_agent.sim.ir.hub_contracts import StackBindingPolicy
from mindie_agent.sim.ir.stack_protocol import AdapterEventIdentity, AdapterGenerationId
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, capture_keys
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import is_wire_null, normalize_json, wire_array
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import (
    KERNEL_READINESS_VALUES,
    KernelReadiness,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario import (
    DOMAIN_WORK_UNITS,
    resolve_default_stack_for_domain,
)
from mindie_agent.sim.schema.stack import (
    CAPTURE_MODE_TO_RUNTIME,
    CAPTURE_MODES,
    FRAMEWORK_REWRITE_KINDS,
    REWRITE_TRACKS,
    STACK_ADAPTER_PROTOCOL_VERSION,
    STACK_TRACKS,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    CacheStateABI,
    CaptureBucketRule,
    CaptureMode,
    FrameworkRewriteKind,
    IterationDecision,
    IterationSchedulerState,
    LaunchConfigCodec,
    LaunchConfigIngress,
    RecipeLoweringBinding,
    ResolvedStackOptions,
    RewriteTrack,
    RuntimeQuantPlan,
    RuntimeStackAdapter,
    SchedulerDone,
    SchedulingContract,
    StackCapabilitySpec,
    StackHooks,
    StackLoweringPlan,
    StackPairs,
    StackRuntimePolicy,
    StackTrack,
    StackValue,
    StarsSubmitPolicy,
    WaitForEvent,
    WorkloadDomain,
    WorkUnitKind,
    resolve_checkpoint_cache_abis,
    resolve_checkpoint_tensor_abi,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .protocol import (
    ServingStackAdapter,
    checkpoint_layer_prefix,
    checkpoint_layer_roles,
    positive_option_int,
    resolve_stack_tensor_quant,
    stack_integer,
    stack_label,
    stack_layer_plans,
    stars_replay_mode,
)

STACK_ENTRY_POINT_GROUP = 'mindie_agent.sim.stacks'
DEFAULT_KV_BLOCK_SIZE = 128
DEFAULT_LATENT_PATCHES = 4096
DEFAULT_CFG_BRANCHES = 2
DEFAULT_TEXT_ENCODE_TOKENS = 256
DEFAULT_FULL_CAPTURE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_PIECEWISE_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
MX_BLOCK_ELEMENTS = 32
FP8_BLOCK_ELEMENTS = 128
INT4_GROUP_ELEMENTS = 128
FP32_SCALE_BYTES = 4
FP16_SCALE_BYTES = 2
E8M0_SCALE_BYTES = 1
KV_CACHE_PLANES = 2
DIFFUSION_PHASES = frozenset({"denoise_step", "vae_decode", "text_encode"})

DEFAULT_DOMAIN_WORK_UNITS: Mapping[WorkloadDomain, WorkUnitKind] = {
    "llm": "prefill_decode_step",
    "vlm": "prefill_decode_step",
    "diffusion": "denoise_timestep",
    "custom": "custom_step",
}
_DOMAIN_DEFAULT_PHASES: Mapping[WorkloadDomain, tuple[str, ...]] = {
    "llm": ("prefill", "decode", "mixed"),
    "vlm": ("prefill", "decode", "mixed"),
    "diffusion": ("denoise_step", "vae_decode", "text_encode"),
    "custom": ("prefill", "decode", "mixed", "denoise_step"),
}
_DOMAIN_PREFERRED_STACKS: Mapping[WorkloadDomain, tuple[str, ...]] = {
    "llm": ("vllm-ascend",),
    "vlm": ("vllm-ascend",),
    "diffusion": ("diffusion-native",),
    "custom": (),
}
_BASELINE_FALLBACK_ORDER: tuple[str, ...] = ("ideal-target", "raw-eager")
_BASELINE_STACK_IDS = frozenset(_BASELINE_FALLBACK_ORDER)

_ASCEND_EXACT_TOKENS = frozenset({
    "ascend", "a2", "a3", "a5", "arch20", "arch22", "arch35", "dav_3510",
})
_ASCEND_HW_PREFIXES = (
    "ascend", "dav_", "davinci", "atlas", "cann", "910b", "910c", "910_", "950",
)
_NVIDIA_EXACT_TOKENS = frozenset({
    "nvidia", "cuda", "hopper", "blackwell", "ampere", "ada",
})
_NVIDIA_HW_PREFIXES = (
    "nvidia", "cuda", "h100", "h200", "h800", "b100", "b200", "gb200", "a100", "sm_",
)


def stack_binding_policy(
    plan: StackLoweringPlan,
    *,
    phase: Literal["prefill", "decode", "mixed", "denoise"],
    role: Literal["colocated", "pd_prefill", "pd_decode"],
    caller_pins: tuple[tuple[str, str], ...] = (),
    max_query_tokens: Slot[int] = EMPTY_SLOT,
) -> StackBindingPolicy:
    """Project active stack recipes and retain the caller's independent pins."""
    bindings = tuple(
        StackBindingEntry(entry.selector, KernelId(entry.recipe_id))
        for entry in plan.recipe_bindings
        if plan.stack_id != "raw-eager"
        and (not entry.phase.present or entry.phase.value == phase)
        and (not entry.min_query_tokens.present or (max_query_tokens.present and max_query_tokens.value >= entry.min_query_tokens.value))
        and (not entry.max_query_tokens.present or (max_query_tokens.present and max_query_tokens.value <= entry.max_query_tokens.value))
    )
    return StackBindingPolicy(plan.stack_id, phase, role,
                              tuple(AbiPinBinding(selector, KernelId(pin)) for selector, pin in caller_pins), bindings)


def normalize_hardware_backend(hardware_family: str) -> Slot[str]:
    """Normalize a hardware family / SKU string to a canonical backend label."""
    raw = hardware_family.strip().lower()
    if not raw:
        return EMPTY_SLOT
    if raw in {"ascend", "nvidia", "generic"}:
        return Slot.of(raw)
    if raw == "custom":
        return Slot.of("generic")
    tokens = {tok for part in raw.replace("-", "_").split() for tok in part.split("_") if tok}
    if raw in _ASCEND_EXACT_TOKENS or (tokens & _ASCEND_EXACT_TOKENS) or raw.startswith(_ASCEND_HW_PREFIXES):
        return Slot.of("ascend")
    if raw in _NVIDIA_EXACT_TOKENS or (tokens & _NVIDIA_EXACT_TOKENS) or raw.startswith(_NVIDIA_HW_PREFIXES):
        return Slot.of("nvidia")
    return Slot.of(raw)


def _canonical_alias(stack_id: str) -> str:
    return stack_id.strip().lower().replace("_", "-")


def _simulation_capabilities(adapter: RuntimeStackAdapter) -> StackCapabilitySpec:
    cap = adapter.capabilities()
    if not isinstance(cap, StackCapabilitySpec):
        raise ModelingError(
            f"stack_adapter_capabilities_invalid:{type(adapter).__name__}"
        )
    return cap


_manifest_abi_for_tag = resolve_checkpoint_tensor_abi


def _wire_text(value: JsonValue) -> str:
    return "" if is_wire_null(value) or not value else str(value).strip()


def _parse_manifest_capture_mode(raw: JsonValue) -> tuple[CaptureMode, str]:
    label = "none" if is_wire_null(raw) else str(raw).strip().lower()
    if label == "eager":
        return "none", "eager"
    if label not in CAPTURE_MODES:
        raise ModelingError(f"stack_manifest_capture_mode_invalid:{raw!r}")
    return stack_label(label, CAPTURE_MODES, "capture_mode"), ("eager" if label == "none" else label)


def _manifest_pairs(raw: JsonValue, context: str) -> StackPairs:
    if isinstance(raw, dict):
        return tuple(sorted(raw.items()))
    result: list[tuple[str, StackValue]] = []
    for row in wire_array(raw, context):
        if not isinstance(row, list) or len(row) != 2:
            raise ModelingError(context)
        result.append((str(row[0]), row[1]))
    return tuple(result)


def _manifest_int_slot(raw: JsonValue, field: str) -> Slot[int]:
    if is_wire_null(raw):
        return EMPTY_SLOT
    if type(raw) is not int:
        raise ModelingError(f"stack_manifest_integer_invalid:{field}:{raw!r}")
    return Slot.of(raw)


def _parse_manifest_recipe_bindings(raw: JsonValue) -> tuple[RecipeLoweringBinding, ...]:
    if is_wire_null(raw):
        return ()
    out: list[RecipeLoweringBinding] = []
    for entry in wire_array(raw, "stack_manifest_recipe_bindings_invalid"):
        if not isinstance(entry, dict):
            raise ModelingError(f"stack_manifest_recipe_binding_entry_invalid:{entry!r}")
        selector = _wire_text(entry.get("selector", JsonNull.NULL))
        recipe_id = _wire_text(entry.get("recipe_id", JsonNull.NULL))
        if not selector or not recipe_id:
            raise ModelingError("stack_manifest_recipe_binding_empty_fields")
        phase = entry.get("phase", JsonNull.NULL)
        if not is_wire_null(phase) and not isinstance(phase, str):
            raise ModelingError(f"stack_manifest_recipe_binding_phase_invalid:{phase!r}")
        out.append(RecipeLoweringBinding(
            selector=selector,
            recipe_id=recipe_id,
            options=_manifest_pairs(entry.get("options", []), "stack_manifest_recipe_options_invalid"),
            phase=Slot.of(phase) if isinstance(phase, str) else EMPTY_SLOT,
            min_query_tokens=_manifest_int_slot(entry.get("min_query_tokens", JsonNull.NULL), "min_query_tokens"),
            max_query_tokens=_manifest_int_slot(entry.get("max_query_tokens", JsonNull.NULL), "max_query_tokens"),
            collective_policy=_manifest_pairs(entry.get("collective_policy", []), "stack_manifest_collective_policy_invalid"),
        ))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class _ManifestDeclaration:
    capabilities: StackCapabilitySpec
    baseline_revision: str
    cann_toolkit_revision: str
    name: str
    default_track: Slot[StackTrack]
    allowed_rewrite_tracks: tuple[RewriteTrack, ...]
    allowed_rewrite_classes: frozenset[KernelReadiness]
    allowed_framework_rewrites: tuple[FrameworkRewriteKind, ...]
    lowering_passes: tuple[str, ...]
    recipe_bindings: tuple[RecipeLoweringBinding, ...]
    capture_mode: CaptureMode
    capture_mode_label: str
    default_checkpoints: Mapping[str, str]
    source_label: str


def _validate_manifest_payload(data: Mapping[str, JsonValue], source_label: str) -> _ManifestDeclaration:
    schema = data.get("schema")
    if not isinstance(schema, str) or schema not in SUPPORTED_STACK_MANIFEST_SCHEMAS:
        raise ModelingError(
            f"stack_manifest_schema_invalid:{source_label}:expected={STACK_MANIFEST_SCHEMA}:got={schema!r}"
        )
    stack_id = _wire_text(data.get("stack_id", JsonNull.NULL)) or _wire_text(data.get("name", JsonNull.NULL))
    if not stack_id:
        raise ModelingError(f"stack_manifest_stack_id_required:{source_label}")
    revision = data.get("manifest_revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ModelingError(f"stack_manifest_revision_required:{source_label}")

    def labels(field: str, default: list[JsonValue]) -> tuple[str, ...]:
        raw = data.get(field, default)
        return tuple(str(item).strip() for item in wire_array(raw, f"stack_manifest_{field}_invalid:{source_label}"))

    domains = tuple(
        stack_label(label.lower(), WORKLOAD_DOMAINS, f"domain:{source_label}")
        for label in labels("supported_domains", [])
    )
    if not domains:
        raise ModelingError(f"stack_manifest_domains_required:{source_label}")
    if is_wire_null(data.get("supported_work_units", JsonNull.NULL)):
        work_units = tuple(dict.fromkeys((unit for domain in domains for unit in sorted(DOMAIN_WORK_UNITS[domain])), True))
    else:
        work_units = tuple(
            stack_label(label.lower(), WORK_UNIT_KINDS, f"work_unit:{source_label}")
            for label in labels("supported_work_units", [])
        )
        if not work_units:
            raise ModelingError(f"stack_manifest_work_units_invalid:{source_label}")
    hardware = tuple(label.lower() for label in labels("supported_hardware_backends", ["ascend", "nvidia", "generic"]))
    if not hardware:
        raise ModelingError(f"stack_manifest_hardware_backends_invalid:{source_label}")
    if is_wire_null(data.get("supported_phases", JsonNull.NULL)):
        phases = tuple(dict.fromkeys((phase for domain in domains for phase in _DOMAIN_DEFAULT_PHASES[domain]), True))
    else:
        phases = labels("supported_phases", [])
        if not phases:
            raise ModelingError(f"stack_manifest_phases_invalid:{source_label}")
    checkpoints = labels("supported_checkpoint_formats", [
        "modelslim_description", "hf_quantization_config", "unquantized_native", "explicit_synthetic_preset",
    ])
    tracks = tuple(stack_label(label.lower(), STACK_TRACKS, f"track:{source_label}") for label in labels("supported_tracks", ["shipping"]))
    if not tracks:
        raise ModelingError(f"stack_manifest_tracks_invalid:{source_label}")
    default_track: Slot[StackTrack] = EMPTY_SLOT
    if not is_wire_null(raw_track := data.get("default_track", JsonNull.NULL)):
        if not isinstance(raw_track, str) or raw_track not in tracks:
            raise ModelingError(f"stack_manifest_default_track_unsupported:{source_label}:{raw_track}")
        default_track = Slot.of(stack_label(raw_track, STACK_TRACKS, "default_track"))
    rewrite_tracks = tuple(
        stack_label(label.lower(), REWRITE_TRACKS, f"rewrite_track:{source_label}")
        for label in labels("allowed_rewrite_tracks", ["config"])
    )
    classes = {
        stack_label(label.lower(), KERNEL_READINESS_VALUES, f"rewrite_class:{source_label}")
        for label in labels("allowed_rewrite_classes", ["shipping"])
    }
    if "kernel_new" in rewrite_tracks:
        classes.add("synthesized_target")
    if "kernel_tune" in rewrite_tracks:
        classes.add("tiler_extension")
    if not classes:
        classes.add("shipping")
    framework_rewrites = tuple(
        stack_label(label.lower(), FRAMEWORK_REWRITE_KINDS, f"framework_rewrite:{source_label}")
        for label in labels("allowed_framework_rewrites", [])
    )
    capture_mode, capture_label = _parse_manifest_capture_mode(data.get("capture_mode", "none"))
    declared_checkpoints = data.get("default_checkpoints")
    default_checkpoints = (
        {key: str(value) for key, value in declared_checkpoints.items()}
        if isinstance(declared_checkpoints, dict)
        else {}
    )
    capabilities = StackCapabilitySpec(
        stack_id=stack_id,
        manifest_revision=revision.strip(),
        supported_domains=domains,
        supported_work_units=work_units,
        supported_hardware_backends=hardware,
        supported_phases=phases,
        supported_checkpoint_formats=checkpoints,
        supported_tracks=tracks,
        supported_recipe_ids=frozenset(labels("supported_recipe_ids", [])),
        has_launch_codec=False,
        protocol_version=str(data.get("protocol_version", STACK_ADAPTER_PROTOCOL_VERSION)),
    )
    return _ManifestDeclaration(
        capabilities=capabilities,
        baseline_revision=_wire_text(data.get("baseline_revision", JsonNull.NULL)),
        cann_toolkit_revision=_wire_text(data.get("cann_toolkit_revision", JsonNull.NULL)),
        name=_wire_text(data.get("name", JsonNull.NULL)) or stack_id,
        default_track=default_track,
        allowed_rewrite_tracks=rewrite_tracks,
        allowed_rewrite_classes=frozenset(classes),
        allowed_framework_rewrites=framework_rewrites,
        lowering_passes=labels("lowering_passes", []),
        recipe_bindings=_parse_manifest_recipe_bindings(data.get("recipe_bindings", JsonNull.NULL)),
        capture_mode=capture_mode,
        capture_mode_label=capture_label,
        default_checkpoints=default_checkpoints,
        source_label=source_label,
    )


class ManifestStackAdapter:
    """Declarative ``RuntimeStackAdapter`` instantiated from a JSON manifest file."""

    def __init__(self, manifest: Mapping[str, JsonValue], *, source_label: str = "manifest.json") -> None:
        self._spec = _validate_manifest_payload(manifest, source_label)
        self.runtime_stack_profile = load_runtime_stack_manifest(manifest)
        self.default_track = self._spec.default_track
        self._capabilities = self._spec.capabilities

    def capabilities(self) -> StackCapabilitySpec:
        return self._capabilities

    def default_checkpoint_for(
        self, canonical_model: str, hardware: Hardware
    ) -> Slot[str]:
        del hardware
        repo = self._spec.default_checkpoints.get(canonical_model)
        return Slot.of(repo) if repo is not None else Slot()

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
        del model, hardware, parallel, field_origins
        if track not in self._capabilities.supported_tracks:
            raise ModelingError(
                f"stack_track_unsupported:stack={self._capabilities.stack_id}:track={track}"
            )
        req = dict(requested_options)
        cap_mode: CaptureMode = "none" if track == "eager" else self._spec.capture_mode
        full_keys = () if cap_mode in {"none", "piecewise"} else DEFAULT_FULL_CAPTURE_BUCKETS
        pw_keys = () if cap_mode in {"none", "full", "decode_only_graph_capture"} else DEFAULT_PIECEWISE_BUCKETS
        capture_rule = CaptureBucketRule(
            mode=cap_mode,
            full_keys=full_keys,
            piecewise_keys=pw_keys,
            fallback_mode="piecewise" if cap_mode == "full_and_piecewise" else "eager",
        )
        raw_kv_block = req.get("kv_block_size", JsonNull.NULL)
        kv_block_size = (
            positive_option_int(raw_kv_block, "manifest_kv_block_size_invalid")
            if not is_wire_null(raw_kv_block)
            else DEFAULT_KV_BLOCK_SIZE
        )
        dispositions = tuple((k, "accepted", "manifest_option_applied") for k in sorted(req))
        effective: JsonObject = {
            "capture_mode": "eager" if cap_mode == "none" else self._spec.capture_mode_label,
            "kv_block_size": kv_block_size,
            "role": role,
            "manifest_source": self._spec.source_label,
        }
        if any(k in req for k in ("latent_patches", "cfg_branches", "text_encode_tokens")):
            patches = positive_option_int(req.get("latent_patches", DEFAULT_LATENT_PATCHES), "diffusion_latent_patches_invalid")
            cfg = positive_option_int(req.get("cfg_branches", DEFAULT_CFG_BRANCHES), "diffusion_cfg_branches_invalid")
            text_toks = positive_option_int(req.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "diffusion_text_tokens_invalid")
            effective["latent_patches"] = patches
            effective["cfg_branches"] = cfg
            effective["text_encode_tokens"] = text_toks
            effective["tokens_per_denoise_step"] = patches * cfg
        return ResolvedStackOptions(
            stack_id=self._capabilities.stack_id,
            track=track,
            requested_mechanisms=tuple(sorted(req.items())),
            effective_mechanisms=tuple(sorted(effective.items())),
            dispositions=dispositions,
            capture_rule=Slot.of(capture_rule),
            graph_capture_mode=cap_mode,
            graph_capture_keys=full_keys,
            piecewise_capture_keys=pw_keys,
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
        del hardware
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        native_dtype = (checkpoint.native_float_dtype or model.activation_dtype).strip().lower()
        if not native_dtype:
            raise ModelingError(f"stack_native_dtype_required:stack={self._capabilities.stack_id}")
        is_diffusion = phase in DIFFUSION_PHASES
        prefix = checkpoint_layer_prefix(checkpoint, is_diffusion=is_diffusion)
        port_abis: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
        dispositions: list[tuple[str, str, str]] = []
        layers = stack_layer_plans(model)
        for plan in layers:
            native_id = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
            for logical_role, expert_id in checkpoint_layer_roles(plan, checkpoint, is_diffusion=is_diffusion, recurrent_roles=False):
                tensor_path = f"{prefix}.{native_id}.{logical_role}"
                tag, matched = resolve_stack_tensor_quant(
                    checkpoint,
                    tensor_path,
                    scope="target",
                    source_native_layer_id=Slot.of(native_id),
                    expert_id=expert_id,
                    probe_weight_alias=False, use_synthetic_preset=False,
                )
                abi = _manifest_abi_for_tag(tag, native_dtype, matched)
                port_abis.append((("target", plan.index, logical_role), abi))
                dispositions.append((tensor_path, tag, "manifest_checkpoint_precision_honored"))
        for rule in checkpoint.rules:
            _manifest_abi_for_tag(rule.raw_tag, native_dtype, Slot.of(rule))
        for exc in checkpoint.layer_exceptions:
            _manifest_abi_for_tag(exc.raw_tag, native_dtype)
        if is_diffusion:
            kv_abis: tuple[CacheStateABI, ...] = ()
            idx_abis: tuple[CacheStateABI, ...] = ()
            rec_abis: tuple[CacheStateABI, ...] = ()
        else:
            eff = dict(options.effective_mechanisms)
            kv_block = stack_integer(eff.get("kv_block_size") or DEFAULT_KV_BLOCK_SIZE, "manifest_kv_block_size_invalid")
            kv_abis, idx_abis, rec_abis = resolve_checkpoint_cache_abis(
                layers, checkpoint, parallel, native_dtype,
                role=role, phase=phase, kv_block_size=kv_block,
            )
        return RuntimeQuantPlan(
            checkpoint_digest=checkpoint.digest(),
            stack_id=self._capabilities.stack_id,
            port_abis=tuple(port_abis),
            packed_groups=(),
            kv_cache_abi=kv_abis,
            index_cache_abi=idx_abis,
            recurrent_state_abi=rec_abis,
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
        del model, quant_plan, hardware, parallel
        if options.track == "eager":
            allowed_tracks: tuple[RewriteTrack, ...] = ()
            allowed_classes: frozenset[KernelReadiness] = frozenset({"shipping"})
            allowed_fw: tuple[FrameworkRewriteKind, ...] = ()
            passes: tuple[str, ...] = ()
            bindings: tuple[RecipeLoweringBinding, ...] = ()
        else:
            allowed_tracks = self._spec.allowed_rewrite_tracks
            allowed_classes = self._spec.allowed_rewrite_classes
            allowed_fw = self._spec.allowed_framework_rewrites
            passes = self._spec.lowering_passes
            bindings = self._spec.recipe_bindings
        scheduling = SchedulingContract(
            capture_bucket_rule=options.capture_rule,
            stars_submit_policy=(
                StarsSubmitPolicy(
                    die_id=0,
                    stream_id="main",
                    owner_kind="aic",
                    replay_mode=stars_replay_mode(options.capture_rule, options.graph_capture_mode),
                ),
            ),
            chunked_prefill_enabled=not set(self._capabilities.supported_domains).issubset({"diffusion"}),
        )
        return StackLoweringPlan(
            stack_id=self._capabilities.stack_id,
            track=options.track,
            recipe_bindings=bindings,
            lowering_passes=passes,
            allowed_rewrite_classes=allowed_classes,
            allowed_rewrite_tracks=allowed_tracks,
            allowed_framework_rewrites=allowed_fw,
            scheduling=scheduling,
            binding_origins=(("stack", "stack_profile"),),
            collective_policy=options.collective_policy,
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
        priorities = dict(state.request_priorities)
        progress = {rid: (ctx, rem) for rid, ctx, rem in state.request_progress}
        views: list[RequestView] = []
        batch_budget = state.max_num_batched_tokens
        used_tokens = 0
        if phase in DIFFUSION_PHASES:
            if phase == "denoise_step":
                q_len = stack_integer(eff.get("tokens_per_denoise_step", DEFAULT_LATENT_PATCHES * DEFAULT_CFG_BRANCHES), "manifest_tokens_per_denoise_step_invalid")
                exec_mode = "denoise_timestep"
            elif phase == "text_encode":
                q_len = stack_integer(eff.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "manifest_text_encode_tokens_invalid")
                exec_mode = "text_encode"
            else:
                q_len = stack_integer(eff.get("latent_patches", DEFAULT_LATENT_PATCHES), "manifest_latent_patches_invalid")
                exec_mode = "vae_decode"
            for rid in state.ready_request_ids:
                if len(views) >= state.max_num_seqs:
                    break
                if used_tokens + q_len > batch_budget:
                    continue
                views.append(
                    RequestView.create(
                        request_id=rid,
                        q_len=q_len,
                        context=0,
                        samples=False,
                        phase=phase,
                        semantic_phase=phase,
                        execution_mode=exec_mode,
                        priority=priorities.get(rid, 0),
                        draft_verify=False,
                        draft_prepare=False,
                    )
                )
                used_tokens += q_len
        else:
            input_budget = (
                min(batch_budget, state.max_num_input_tokens.value)
                if state.max_num_input_tokens.present
                else batch_budget
            )
            used_input_tokens = 0
            for rid in state.ready_request_ids:
                if len(views) >= state.max_num_seqs or used_tokens >= batch_budget:
                    break
                ctx, rem = progress.get(rid, (0, 0 if phase == "decode" else 1))
                is_decode_req = phase == "decode" or (phase == "mixed" and rem <= 0)
                if is_decode_req:
                    q_len = 1
                    if used_tokens + q_len > batch_budget:
                        continue
                    req_phase = "decode"
                    samples = True
                else:
                    raw_q = max(1, rem)
                    avail = min(batch_budget - used_tokens, input_budget - used_input_tokens)
                    if avail <= 0:
                        continue
                    if state.chunked_prefill:
                        q_len = min(raw_q, avail)
                    elif raw_q <= avail:
                        q_len = raw_q
                    else:
                        continue
                    req_phase = "prefill"
                    samples = q_len >= raw_q
                    used_input_tokens += q_len
                views.append(
                    RequestView.create(
                        request_id=rid,
                        q_len=q_len,
                        context=ctx,
                        samples=samples,
                        phase=req_phase,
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
                f"iteration_step_exceeds_token_budget:stack={self._capabilities.stack_id}:phase={phase}:budget={batch_budget}"
            )
        return IterationPlan(requests=tuple(views), reason="scheduled", all_request_ids=state.ready_request_ids)

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]:
        return Slot()


def load_manifest_stack(path: Path | str | Mapping[str, JsonValue]) -> ManifestStackAdapter:
    """Load and validate a custom stack plugin from a JSON manifest file or mapping."""
    if isinstance(path, Mapping):
        return ManifestStackAdapter(path, source_label="inline_manifest")
    manifest_path = Path(path)
    return ManifestStackAdapter(read_stack_manifest(manifest_path), source_label=manifest_path.name)


StackAdapter = RuntimeStackAdapter | ServingStackAdapter[LaunchConfigIngress]


def _builtin_adapters() -> tuple[StackAdapter, ...]:
    from .diffusion_native.adapter import DiffusionNativeStackAdapter
    from .ideal_target.adapter import IdealTargetStackAdapter
    from .raw_eager.adapter import RawEagerStackAdapter

    try:
        from .vllm_ascend.adapter import VllmAscendStackAdapter
    except ModuleNotFoundError as exc:
        package = "mindie_agent.sim.stacks.vllm_ascend"
        if exc.name not in {package, f"{package}.adapter"}:
            raise
        return IdealTargetStackAdapter(), RawEagerStackAdapter(), DiffusionNativeStackAdapter()
    return VllmAscendStackAdapter(), IdealTargetStackAdapter(), RawEagerStackAdapter(), DiffusionNativeStackAdapter()


@runtime_checkable
class _ProfileProvider(Protocol):
    @property
    def runtime_stack_profile(self) -> RuntimeStackProfile: ...


@runtime_checkable
class _PolicyProvider(Protocol):
    def runtime_policy(self) -> StackRuntimePolicy: ...


class _StackFactory(Protocol):
    def __call__(self) -> StackAdapter: ...


@dataclass(frozen=True, slots=True)
class _StackRegistration:
    stack_id: str
    adapter: Slot[StackAdapter] = EMPTY_SLOT
    simulation: Slot[StackCapabilitySpec] = EMPTY_SLOT
    profile: Slot[RuntimeStackProfile] = EMPTY_SLOT
    generation: Slot[AdapterGenerationId] = EMPTY_SLOT


def _adapter_registration(adapter: StackAdapter) -> _StackRegistration:
    capability = Slot.of(_simulation_capabilities(adapter)) if isinstance(adapter, RuntimeStackAdapter) else EMPTY_SLOT
    if isinstance(adapter, ServingStackAdapter):
        if any(not isinstance(value, str) or not value.strip() for value in (
            adapter.stack_id, adapter.stack_label, adapter.default_stack_revision,
        )):
            raise ModelingError("serving_stack_identity_invalid")
        if capability.present and _canonical_alias(capability.value.stack_id) != _canonical_alias(adapter.stack_id):
            raise ModelingError(f"stack_adapter_identity_mismatch:{capability.value.stack_id}:{adapter.stack_id}")
        stack_id = capability.value.stack_id if capability.present else adapter.stack_id
    elif capability.present:
        stack_id = capability.value.stack_id
    else:
        raise ModelingError(f"stack_adapter_protocol_invalid:{type(adapter).__name__}")
    profile: Slot[RuntimeStackProfile] = EMPTY_SLOT
    if isinstance(adapter, _ProfileProvider):
        declared = adapter.runtime_stack_profile
        if not isinstance(declared, RuntimeStackProfile):
            raise ModelingError(f"stack_adapter_profile_invalid:{stack_id}")
        profile = Slot.of(declared)
    return _StackRegistration(stack_id, Slot.of(adapter), capability, profile, Slot.of(AdapterGenerationId(uuid4().hex)))


@dataclass(frozen=True, slots=True)
class _PendingAdapterEvent:
    identity: AdapterEventIdentity
    cancellation_requested: bool = False


_EventSlot = tuple[str, str, str]


class RuntimeStackRegistry:
    """Thread-safe registration and discovery for simulation and serving adapters."""

    def __init__(self, *, auto_discover: bool = True) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, _StackRegistration] = {}
        self._candidates: dict[WorkloadDomain, tuple[StackCapabilitySpec, ...]] = {}
        self._events: dict[_EventSlot, _PendingAdapterEvent] = {}
        self._last_event_version: dict[_EventSlot, tuple[int, int]] = {}
        self._auto_discover = auto_discover
        self._discovered = False

    def _ensure_discovered(self) -> None:
        with self._lock:
            if self._discovered or not self._auto_discover:
                return
            discovered: dict[str, _StackRegistration] = {}
            for adapter in _builtin_adapters():
                entry = _adapter_registration(adapter)
                discovered[_canonical_alias(entry.stack_id)] = entry
            for ep in importlib_metadata.entry_points(group=STACK_ENTRY_POINT_GROUP):
                loaded: StackAdapter | _StackFactory = ep.load()
                if callable(loaded):
                    entry = _adapter_registration(loaded())
                elif isinstance(loaded, (RuntimeStackAdapter, ServingStackAdapter)):
                    entry = _adapter_registration(loaded)
                else:
                    raise ModelingError(f"stack_plugin_factory_missing:{ep.name}")
                discovered.setdefault(_canonical_alias(entry.stack_id), entry)
            self._entries.update(discovered)
            self._candidates.clear()
            self._discovered = True

    def register(self, adapter: StackAdapter, *, replace: bool = False) -> StackAdapter:
        entry = _adapter_registration(adapter)
        key = _canonical_alias(entry.stack_id)
        self._ensure_discovered()
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if existing.adapter.present and not replace:
                    raise ModelingError(f"stack_already_registered:{entry.stack_id}")
                self._retire_generation(key)
                entry = replace_record(entry, profile=entry.profile if entry.profile.present else existing.profile)
            self._entries[key] = entry
            self._candidates.clear()
        return adapter

    def register_profile(self, profile: RuntimeStackProfile) -> RuntimeStackProfile:
        key = _canonical_alias(profile.name)
        if not key:
            raise ModelingError("invalid_runtime_stack_profile")
        self._ensure_discovered()
        with self._lock:
            entry = self._entries.get(key, _StackRegistration(profile.name))
            self._entries[key] = replace_record(entry, profile=Slot.of(profile))
            self._candidates.clear()
        return profile

    def lookup_profile(self, stack_id: str) -> Slot[RuntimeStackProfile]:
        # Reading immutable packaged profiles does not require plugin discovery.
        with self._lock:
            entry = self._entries.get(_canonical_alias(stack_id))
            return entry.profile if entry is not None else EMPTY_SLOT

    def profile_names(self) -> tuple[str, ...]:
        self._ensure_discovered()
        with self._lock:
            return tuple(entry.profile.value.name for entry in self._entries.values() if entry.profile.present)

    def unregister(self, stack_id: str) -> Slot[StackAdapter]:
        self._ensure_discovered()
        with self._lock:
            key = _canonical_alias(stack_id)
            self._retire_generation(key)
            entry = self._entries.pop(key, None)
            self._candidates.clear()
            return entry.adapter if entry is not None else EMPTY_SLOT

    def _retire_generation(self, key: str) -> None:
        if any(slot[0] == key for slot in self._events):
            raise ModelingError(f"stack_generation_requires_drain_or_cancellation:{key}")
        self._last_event_version = {
            slot: version for slot, version in self._last_event_version.items() if slot[0] != key
        }

    def generation(self, stack_id: str) -> AdapterGenerationId:
        self._ensure_discovered()
        with self._lock:
            entry = self._entries.get(_canonical_alias(stack_id))
            if entry is None or not entry.generation.present:
                raise ModelingError(f"stack_not_registered:{stack_id}")
            return entry.generation.value

    @staticmethod
    def _event_slot(event: AdapterEventIdentity) -> _EventSlot:
        return _canonical_alias(event.adapter_id), event.plane_id, event.slot_id

    def begin_event(self, event: AdapterEventIdentity) -> None:
        slot = self._event_slot(event)
        with self._lock:
            if self.generation(event.adapter_id) != event.generation_id:
                raise ModelingError("stack_event_stale_generation")
            if slot in self._events:
                raise ModelingError("stack_event_slot_pending")
            version = event.incarnation, event.version
            if version <= self._last_event_version.get(slot, (-1, -1)):
                raise ModelingError("stack_event_stale_slot_version")
            self._events[slot] = _PendingAdapterEvent(event)
            self._last_event_version[slot] = version

    def _pending_event(self, event: AdapterEventIdentity) -> tuple[_EventSlot, _PendingAdapterEvent]:
        slot = self._event_slot(event)
        pending = self._events.get(slot)
        if pending is None or pending.identity != event:
            raise ModelingError("stack_event_callback_identity_mismatch")
        return slot, pending

    def complete_event(self, event: AdapterEventIdentity) -> None:
        with self._lock:
            slot, pending = self._pending_event(event)
            if pending.cancellation_requested:
                raise ModelingError("stack_event_awaiting_cancellation_acknowledgment")
            del self._events[slot]

    def request_cancellation(self, event: AdapterEventIdentity) -> None:
        with self._lock:
            slot, pending = self._pending_event(event)
            self._events[slot] = replace_record(pending, cancellation_requested=True)

    def acknowledge_cancellation(self, event: AdapterEventIdentity) -> None:
        with self._lock:
            slot, pending = self._pending_event(event)
            if not pending.cancellation_requested:
                raise ModelingError("stack_event_cancellation_not_requested")
            del self._events[slot]

    def get(self, stack_id: str) -> StackAdapter:
        self._ensure_discovered()
        key = _canonical_alias(stack_id)
        if not key:
            raise ModelingError("requested_stack_invalid")
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or not entry.adapter.present:
                raise ModelingError(f"stack_not_registered:{stack_id}:available={list(self.list_stacks())}")
            return entry.adapter.value

    def get_serving(self, stack_id: str) -> ServingStackAdapter[LaunchConfigIngress]:
        adapter = self.get(stack_id)
        if not isinstance(adapter, ServingStackAdapter):
            raise ModelingError(f"stack_serving_protocol_unsupported:{stack_id}")
        return adapter

    def runtime_policy(self, stack_id: str) -> StackRuntimePolicy:
        if not stack_id:
            return StackRuntimePolicy()
        self._ensure_discovered()
        with self._lock:
            entry = self._entries.get(_canonical_alias(stack_id))
        if entry is None or not entry.adapter.present or not isinstance(adapter := entry.adapter.value, _PolicyProvider):
            return StackRuntimePolicy()
        policy = adapter.runtime_policy()
        if not isinstance(policy, StackRuntimePolicy):
            raise ModelingError(f"stack_runtime_policy_invalid:{stack_id}")
        return policy

    def list_stacks(self, *, domain: Slot[WorkloadDomain] = EMPTY_SLOT) -> tuple[str, ...]:
        self._ensure_discovered()
        if domain.present and domain.value not in WORKLOAD_DOMAINS:
            raise ModelingError(f"workload_domain_invalid:{domain!r}")
        with self._lock:
            return tuple(sorted(
                entry.stack_id for entry in self._entries.values()
                if entry.adapter.present and (
                    not domain.present or (entry.simulation.present and entry.simulation.value.supports_domain(domain.value))
                )
            ))

    def _ordered_candidates_for_domain(self, domain: WorkloadDomain) -> tuple[StackCapabilitySpec, ...]:
        with self._lock:
            if domain not in self._candidates:
                preferred = _DOMAIN_PREFERRED_STACKS[domain]
                alternatives = sorted(self._entries.keys() - _BASELINE_STACK_IDS)
                ordered = dict.fromkeys((*preferred, *alternatives, *_BASELINE_FALLBACK_ORDER), True)
                self._candidates[domain] = tuple(
                    entry.simulation.value for key in ordered
                    if (entry := self._entries.get(key)) is not None and entry.simulation.present
                )
            return self._candidates[domain]

    def _get_simulation(self, stack_id: str) -> RuntimeStackAdapter:
        adapter = self.get(stack_id)
        if not isinstance(adapter, RuntimeStackAdapter):
            raise ModelingError(f"stack_simulation_protocol_unsupported:{stack_id}")
        return adapter

    def resolve_for_scenario(
        self,
        requested_stack: Slot[str | Path | Mapping[str, JsonValue]] = EMPTY_SLOT,
        workload_domain: WorkloadDomain = "llm",
        work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
        hardware_family: Slot[str] = EMPTY_SLOT,
        *,
        required_phases: Sequence[str] = (),
        checkpoint_format: Slot[str] = EMPTY_SLOT,
        track: Slot[StackTrack] = EMPTY_SLOT,
        required_recipes: Sequence[str] = (),
    ) -> RuntimeStackAdapter:
        """Resolve ``workload_domain`` + ``work_unit`` first, then validate and return adapter."""
        if workload_domain not in WORKLOAD_DOMAINS:
            raise ModelingError(f"workload_domain_invalid:{workload_domain!r}")
        effective_unit: WorkUnitKind = (
            work_unit.value_or(DEFAULT_DOMAIN_WORK_UNITS[workload_domain])
        )
        if effective_unit not in WORK_UNIT_KINDS:
            raise ModelingError(f"work_unit_kind_invalid:{effective_unit!r}")
        if effective_unit not in DOMAIN_WORK_UNITS[workload_domain]:
            raise ModelingError(
                f"workload_domain_work_unit_mismatch:domain={workload_domain}:"
                f"work_unit={effective_unit}:allowed={sorted(DOMAIN_WORK_UNITS[workload_domain])}"
            )
        hw_backend = normalize_hardware_backend(hardware_family.value) if hardware_family.present else EMPTY_SLOT
        if requested_stack.present and (isinstance(requested_stack.value, Mapping) or str(requested_stack.value).strip()):
            return self._resolve_explicit(
                requested_stack.value,
                workload_domain=workload_domain,
                work_unit=effective_unit,
                hardware_backend=hw_backend,
                required_phases=required_phases,
                checkpoint_format=checkpoint_format,
                track=track,
                required_recipes=required_recipes,
            )
        self._ensure_discovered()
        with self._lock:
            candidates = self._ordered_candidates_for_domain(workload_domain)
            chosen_id = resolve_default_stack_for_domain(
                workload_domain,
                work_unit=Slot.of(effective_unit),
                available_stacks=candidates,
                requested_stack=EMPTY_SLOT,
                required_phases=required_phases,
                hardware_backend=hw_backend,
                checkpoint_format=checkpoint_format,
                track=track,
                required_recipes=required_recipes,
            )
            return self._get_simulation(chosen_id)

    def _resolve_explicit(
        self,
        requested_stack: str | Path | Mapping[str, JsonValue],
        *,
        workload_domain: WorkloadDomain,
        work_unit: WorkUnitKind,
        hardware_backend: Slot[str],
        required_phases: Sequence[str],
        checkpoint_format: Slot[str],
        track: Slot[StackTrack],
        required_recipes: Sequence[str],
    ) -> RuntimeStackAdapter:
        if isinstance(requested_stack, Mapping):
            adapter: RuntimeStackAdapter = load_manifest_stack(requested_stack)
        else:
            is_manifest_path = isinstance(requested_stack, Path)
            if not is_manifest_path:
                req_str = str(requested_stack).strip()
                is_manifest_path = req_str.endswith(".json") or (
                    ("/" in req_str or "\\" in req_str) and Path(req_str).suffix.lower() == ".json"
                )
            if is_manifest_path:
                adapter = load_manifest_stack(requested_stack)
            else:
                adapter = self._get_simulation(str(requested_stack))
        cap = adapter.capabilities()
        resolve_default_stack_for_domain(
            workload_domain,
            work_unit=Slot.of(work_unit),
            available_stacks=(cap,),
            requested_stack=Slot.of(cap.stack_id),
            required_phases=required_phases,
            hardware_backend=hardware_backend,
            checkpoint_format=checkpoint_format,
            track=track,
            required_recipes=required_recipes,
        )
        return adapter


_REGISTRY_LOCK = threading.RLock()
_DEFAULT_REGISTRY: Slot[RuntimeStackRegistry] = EMPTY_SLOT


def default_registry() -> RuntimeStackRegistry:
    """Return the process-wide default ``RuntimeStackRegistry`` (lazily discovered)."""
    global _DEFAULT_REGISTRY
    with _REGISTRY_LOCK:
        if not _DEFAULT_REGISTRY.present:
            _DEFAULT_REGISTRY = Slot.of(RuntimeStackRegistry(auto_discover=True))
        return _DEFAULT_REGISTRY.value


def reset_default_registry() -> RuntimeStackRegistry:
    """Reset the process-wide default registry to a freshly discovered instance."""
    global _DEFAULT_REGISTRY
    with _REGISTRY_LOCK:
        _DEFAULT_REGISTRY = Slot.of(RuntimeStackRegistry(auto_discover=True))
        return _DEFAULT_REGISTRY.value


def register_stack(
    adapter: StackAdapter,
    *,
    replace: bool = False,
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> StackAdapter:
    """Register a simulation or serving adapter under its canonical ID."""
    target = registry.value if registry.present else default_registry()
    return target.register(adapter, replace=replace)


def unregister_stack(
    stack_id: str,
    *,
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> Slot[StackAdapter]:
    """Remove a registered stack adapter by ID."""
    target = registry.value if registry.present else default_registry()
    return target.unregister(stack_id)


def get_stack(
    stack_id: str,
    *,
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> StackAdapter:
    """Retrieve a registered adapter by ID."""
    target = registry.value if registry.present else default_registry()
    return target.get(stack_id)


def inspect_vendor_launch(source: str, requested_stack: Slot[str] = EMPTY_SLOT) -> Slot[JsonObject]:
    """Inspect a vendor launch without registering a simulation adapter."""
    from . import mindie_service_launch, sglang_launch

    extractors: dict[str, tuple[Callable[[str], bool], Callable[[str], JsonObject]]] = {
        "mindie-service": (mindie_service_launch.matches, mindie_service_launch.extract),
        "sglang": (sglang_launch.matches, sglang_launch.extract),
    }
    requested = _canonical_alias(requested_stack.value) if requested_stack.present else ""
    if requested and requested not in extractors:
        return EMPTY_SLOT
    matched = [name for name, (matches, _) in extractors.items() if matches(source)]
    if requested and requested not in matched:
        raise ModelingError(f"vendor_launch_format_mismatch:{requested}")
    if not matched:
        return EMPTY_SLOT
    if len(matched) > 1 and not requested_stack.present:
        raise ModelingError("vendor_launch_stack_ambiguous")
    stack = requested or matched[0]
    try:
        facts = extractors[stack][1](source)
    except (ValueError, TypeError) as exc:
        raise ModelingError(f"vendor_launch_invalid:{stack}") from exc
    return Slot.of({
        "schema": "mindie-sim.script-audit/1", "stack_id": stack, "status": "inspection_only",
        "capability": "stack_execution_binding_unavailable", **facts,
    })


def get_serving_stack(
    stack_id: str,
    *,
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> ServingStackAdapter[LaunchConfigIngress]:
    """Retrieve an adapter with policy qualification and a launch codec."""
    target = registry.value if registry.present else default_registry()
    return target.get_serving(stack_id)


def list_stacks(
    *,
    domain: Slot[WorkloadDomain] = EMPTY_SLOT,
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> tuple[str, ...]:
    """List registered stack IDs, optionally filtered by ``WorkloadDomain``."""
    target = registry.value if registry.present else default_registry()
    return target.list_stacks(domain=domain)


def resolve_stack_for_scenario(
    requested_stack: Slot[str | Path | Mapping[str, JsonValue]] = EMPTY_SLOT,
    workload_domain: WorkloadDomain = "llm",
    work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
    hardware_family: Slot[str] = EMPTY_SLOT,
    *,
    required_phases: Sequence[str] = (),
    checkpoint_format: Slot[str] = EMPTY_SLOT,
    track: Slot[StackTrack] = EMPTY_SLOT,
    required_recipes: Sequence[str] = (),
    registry: Slot[RuntimeStackRegistry] = EMPTY_SLOT,
) -> RuntimeStackAdapter:
    """Resolve and capability-validate the stack adapter for a scenario."""
    target = registry.value if registry.present else default_registry()
    return target.resolve_for_scenario(
        requested_stack=requested_stack,
        workload_domain=workload_domain,
        work_unit=work_unit,
        hardware_family=hardware_family,
        required_phases=required_phases,
        checkpoint_format=checkpoint_format,
        track=track,
        required_recipes=required_recipes,
    )


def _lookup_runtime_profile(stack_id: str) -> Slot[RuntimeStackProfile]:
    return default_registry().lookup_profile(stack_id)


def _register_runtime_profile(profile: RuntimeStackProfile) -> RuntimeStackProfile:
    return default_registry().register_profile(profile)


def _registered_profile_names() -> tuple[str, ...]:
    return default_registry().profile_names()


bind_runtime_profile_registry(_lookup_runtime_profile, _register_runtime_profile, _registered_profile_names)


_LEGACY_ASCEND_STACK = "vllm-ascend"


def hardware_backend_for_machine(hardware: Hardware) -> str:
    probes = (
        hardware.arch_family, hardware.sku, hardware.name,
        hardware.dies[0].arch_family if hardware.dies else "",
        hardware.dies[0].compute_arch.preset if hardware.dies else "",
    )
    backend = normalize_hardware_backend(" ".join(str(probe or "") for probe in probes))
    if backend.present and backend.value in {"ascend", "nvidia"}:
        return backend.value
    return "ascend" if backend.present and "npu" in backend.value else "generic"


def _runtime_policy(stack_id: str) -> StackRuntimePolicy:
    return default_registry().runtime_policy(stack_id)


def register_stack_hooks() -> StackHooks:
    from .vllm_ascend.launch_codec import VllmAscendLaunchCodec
    from .vllm_ascend.wire import (
        encode_abi_wire,
        load_manifest_provenance_index,
        normalize_abi_wire,
        normalize_runtime_wire,
    )

    return StackHooks(
        default_stack_id=_LEGACY_ASCEND_STACK,
        get_adapter=get_stack,
        resolve_adapter=resolve_stack_for_scenario,
        runtime_policy=_runtime_policy,
        hardware_backend=hardware_backend_for_machine,
        capture_rule=runtime_capture_rule,
        normalize_wire=normalize_runtime_wire,
        normalize_abi_wire=normalize_abi_wire,
        encode_abi_wire=encode_abi_wire,
        source_index=load_manifest_provenance_index,
        inspect_vendor_launch=inspect_vendor_launch,
        supports_dynamic_moe_comm=VllmAscendLaunchCodec.supports_dynamic_moe_comm,
    )


@dataclass(frozen=True, slots=True)
class _CaptureRequest:
    stack_id: str
    intents: JsonObject
    decode_requested: bool
    draft_proposals: int
    captured_mode: str
    arch: str

    @classmethod
    def read(cls, fields: JsonObject) -> _CaptureRequest:
        raw_intents = fields.pop("mechanism_lowering_intents", JsonNull.NULL)
        normalized = normalize_json(raw_intents)
        if is_wire_null(normalized):
            intents: JsonObject = {}
        elif isinstance(normalized, dict):
            intents = normalized
        else:
            raise ModelingError("stack_lowering_intents_invalid")
        decode = fields.pop("decode_capture_requested", False)
        proposals = fields.get("draft_proposal_tokens", JsonNull.NULL)
        return cls(
            stack_id=_canonical_alias(_wire_text(fields.get("stack_id", JsonNull.NULL))),
            intents=intents,
            decode_requested=bool(decode) and not is_wire_null(decode),
            draft_proposals=stack_integer(proposals, "draft_proposal_tokens") if proposals and not is_wire_null(proposals) else 0,
            captured_mode=_wire_text(fields.get("captured_execution_mode", JsonNull.NULL)),
            arch=_wire_text(fields.get("arch_family", JsonNull.NULL)),
        )


def _capture_keys(raw: JsonValue) -> tuple[int, ...]:
    if not raw or is_wire_null(raw):
        return ()
    return tuple(stack_integer(item, "capture_key_invalid") for item in wire_array(raw, "capture_keys_invalid"))


def runtime_capture_rule(
    runtime: JsonObject, metadata: JsonObject, *, raw_eager: bool,
) -> CaptureBucketRule:
    """Decode wire capture inputs before the final stack plan is available."""
    request = _CaptureRequest.read(metadata)
    label = "none" if raw_eager else _wire_text(runtime.get("graph_capture_mode", JsonNull.NULL)) or "none"
    if label not in CAPTURE_MODES:
        raise ModelingError(f"capture_bucket_mode_invalid:{label!r}")
    mode = stack_label(label, CAPTURE_MODES, "graph_capture_mode")
    compilation = runtime.get("compilation_config", JsonNull.NULL)
    adapter_policy = _runtime_policy(
        request.stack_id or (_LEGACY_ASCEND_STACK if compilation and not is_wire_null(compilation) else ""),
    )
    if adapter_policy.bind_recipe_intents.present:
        adapter_policy.bind_recipe_intents.value(runtime, request.intents, arch=request.arch)
    if adapter_policy.decode_capture_rule.present:
        return adapter_policy.decode_capture_rule.value(
            runtime, mode, decode_requested=request.decode_requested and not raw_eager,
        )
    full = _capture_keys(runtime.get("graph_capture_keys", JsonNull.NULL)) or _capture_keys(runtime.get("graph_buckets", JsonNull.NULL))
    if request.decode_requested and not raw_eager:
        max_seqs = runtime.get("max_num_seqs", JsonNull.NULL)
        sequences = stack_integer(max_seqs, "max_num_seqs") if max_seqs and not is_wire_null(max_seqs) else 1
        return CaptureBucketRule(
            mode="full" if mode == "full" and request.captured_mode.upper() == "FULL" else "decode_only_graph_capture",
            full_keys=full or tuple(capture_keys(sequences, request.draft_proposals)),
            verify_stride=1 + request.draft_proposals,
        )
    source_mode = next((source for source, pair in CAPTURE_MODE_TO_RUNTIME.items() if pair == (mode, request.captured_mode)), mode)
    return CaptureBucketRule(
        mode=source_mode,
        full_keys=full,
        piecewise_keys=_capture_keys(runtime.get("piecewise_capture_keys", JsonNull.NULL)),
    )


_MIN_REVISION_PREFIX_LEN = 8
_cache_manifest_doc: Callable[[Callable[[str], _ManifestDeclaration]], Callable[[str], _ManifestDeclaration]] = cache


@_cache_manifest_doc
def _read_stack_manifest_doc(stack_pkg: str) -> _ManifestDeclaration:
    path = Path(__file__).resolve().parents[1] / "_data" / "stacks" / f"{stack_pkg}.json"
    return load_manifest_stack(path)._spec


def pinned_stack_manifest_revision(stack_pkg: str = "vllm_ascend") -> str:
    """Return the pinned manifest revision for a packaged stack."""
    return _read_stack_manifest_doc(stack_pkg).capabilities.manifest_revision.lower()


def pinned_cann_toolkit_revision(stack_pkg: str = "vllm_ascend") -> str:
    """Return the pinned CANN toolkit revision for a packaged stack."""
    return _read_stack_manifest_doc(stack_pkg).cann_toolkit_revision


def pinned_stack_abi_version(stack_pkg: str = "vllm_ascend") -> str:
    """Return the canonical pinned CANN and stack ABI identifier."""
    doc = _read_stack_manifest_doc(stack_pkg)
    revision = (doc.baseline_revision or doc.capabilities.manifest_revision).lower()
    cann_version = doc.cann_toolkit_revision.split("-", 1)[0].strip()
    name = doc.name or stack_pkg.replace("_", "-")
    return f"cann-{cann_version}+{name}@{revision[:_MIN_REVISION_PREFIX_LEN]}" if revision and cann_version and name else ""


def _revisions_match(rev_a: str, rev_b: str) -> bool:
    return rev_a == rev_b or (min(len(rev_a), len(rev_b)) >= _MIN_REVISION_PREFIX_LEN and (rev_b.startswith(rev_a) or rev_a.startswith(rev_b)))


def observation_revision_mismatch(row: Mapping[str, JsonValue], *, stack_pkg: str = "vllm_ascend") -> str:
    """Return non-empty mismatch reason on missing, stale, or conflicting L1-L3 build revisions."""
    raw_payload = row.get("payload")
    payload: Mapping[str, JsonValue] = raw_payload if isinstance(raw_payload, dict) else {}
    pairs: list[tuple[str, str]] = []
    for label, src in (("", row), ("payload.", payload)):
        if (val := _wire_text(src.get("vllm_ascend_revision", JsonNull.NULL)).lower()):
            pairs.append((f"{label}vllm_ascend_revision", val))
        stacks = src.get("stack")
        observed = stacks.get(stack_pkg) if isinstance(stacks, dict) else JsonNull.NULL
        if isinstance(observed, dict) and (value := _wire_text(observed.get("revision", JsonNull.NULL)).lower()):
            pairs.append((f"{label}stack.{stack_pkg}.revision", value))
    if not pairs and _wire_text(row.get("level", JsonNull.NULL)).upper() == "L0":
        return ""
    pinned = pinned_stack_manifest_revision(stack_pkg)
    if not pinned:
        raise ModelingError(f"stack_manifest_revision_required:{stack_pkg}")
    if not pairs:
        return f"missing_observation_revision:pinned={pinned[:_MIN_REVISION_PREFIX_LEN]}"
    f0, r0 = pairs[0]
    for fld, rev in pairs[1:]:
        if not _revisions_match(r0, rev):
            return f"conflicting_observation_revisions:{f0}={r0[:_MIN_REVISION_PREFIX_LEN]}:{fld}={rev[:_MIN_REVISION_PREFIX_LEN]}"
    for fld, rev in pairs:
        if not _revisions_match(rev, pinned):
            return f"cross_commit_provenance_mismatch:{fld}={rev[:_MIN_REVISION_PREFIX_LEN]}:pinned={pinned[:_MIN_REVISION_PREFIX_LEN]}"
    return ""


__all__ = [
    "DEFAULT_DOMAIN_WORK_UNITS",
    "MAX_MANIFEST_BYTES",
    "STACK_ENTRY_POINT_GROUP",
    "STACK_MANIFEST_SCHEMA",
    "ManifestStackAdapter",
    "RuntimeStackRegistry",
    "ServingStackAdapter",
    "default_registry",
    "get_serving_stack",
    "get_stack",
    "list_stacks",
    "load_manifest_stack",
    "normalize_hardware_backend",
    "observation_revision_mismatch",
    "pinned_cann_toolkit_revision",
    "pinned_stack_abi_version",
    "pinned_stack_manifest_revision",
    "register_stack",
    "reset_default_registry",
    "resolve_stack_for_scenario",
    "unregister_stack",
]
