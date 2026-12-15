# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stack quantization plans, prepared weights, and checkpoint tensor ABI resolution.

[Role] Define ``PreparedWeightSpec``, ``RuntimeQuantPlan``, and deterministic
  checkpoint weight/tensor ABI resolution helpers.
[Invariants] Strictly typed cache ABI tuples with unique producer ownership.
[Timeouts & Locks] Pure in-memory validation and resolution; no I/O or locks.
[Side-Effect Policy] Strictly immutable records.
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field, replace
from typing import Literal

from mindie_agent.sim.ir.cache_abi import CachePlacementRule as CachePlacementRule
from mindie_agent.sim.ir.cache_abi import CachePlaneABI as CachePlaneABI
from mindie_agent.sim.ir.cache_abi import CacheStateABI as CacheStateABI
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, LookupResult, Slot

from .checkpoint import (
    CHECKPOINT_ORIGINS,
    CheckpointOrigin,
    TensorQuantRule,
)
from .common import ModelingError, dtype_bytes
from .json_wire import WireEncoder, project_json
from .operators import ActivationQuantMode, TensorPrecisionABI
from .stack_admission import (
    int_tuple as _int_tuple,
)
from .stack_admission import (
    nonneg_int as _nonneg_int,
)
from .stack_admission import (
    req_str as _req_str,
)
from .stack_admission import (
    sha256_payload as _sha256_payload,
)


@dataclass(frozen=True, slots=True)
class _PreparedWeightSpecFields:
    allocation_id: str
    source_tensors: tuple[str, ...]
    transform: str
    scope: str
    layer_indices: tuple[int, ...]
    local_shape: tuple[int, ...]
    dtype: str
    layout: str
    extra_metadata_bytes: int = 0
    retains_source_tensors: bool = True
    alias_of: str = ""
    lifetime: Literal["persistent", "load_peak_only"] = "persistent"


@dataclass(frozen=True, slots=True, init=False)
class PreparedWeightSpec(_PreparedWeightSpecFields):
    """Runtime-synthesized or post-load repacked weight copy (0 checkpoint bytes, real HBM)."""

    def __init__(
        self,
        allocation_id: str,
        source_tensors: tuple[str, ...],
        transform: str,
        scope: str,
        layer_indices: tuple[int, ...],
        local_shape: tuple[int, ...],
        dtype: str,
        layout: str,
        extra_metadata_bytes: int = 0,
        retains_source_tensors: bool = True,
        alias_of: str = "",
        lifetime: Literal["persistent", "load_peak_only"] = "persistent",
    ) -> None:
        allocation_id = _req_str(allocation_id, "prepared_weight_id_required")
        transform = _req_str(transform, "prepared_weight_transform_required")
        scope = _req_str(scope, "prepared_weight_scope_required")
        dtype = _req_str(dtype, "prepared_weight_dtype_required").lower()
        layout = _req_str(layout, "prepared_weight_layout_required")
        source_tensors = tuple(_req_str(t, "prepared_weight_source_invalid") for t in source_tensors)
        layer_indices = _int_tuple(layer_indices, "prepared_weight_layers_invalid")
        local_shape = _int_tuple(local_shape, "prepared_weight_shape_invalid")
        extra_metadata_bytes = _nonneg_int(extra_metadata_bytes, "prepared_weight_meta_bytes_invalid")
        if lifetime not in {"persistent", "load_peak_only"}:
            raise ModelingError(f"prepared_weight_lifetime_invalid:{lifetime!r}")
        _PreparedWeightSpecFields.__init__(
            self,
            allocation_id=allocation_id, source_tensors=source_tensors, transform=transform, scope=scope,
            layer_indices=layer_indices, local_shape=local_shape, dtype=dtype, layout=layout,
            extra_metadata_bytes=extra_metadata_bytes, retains_source_tensors=retains_source_tensors,
            alias_of=alias_of, lifetime=lifetime,
        )

    def to_dict(self) -> JsonObject:
        return {
            "allocation_id": self.allocation_id,
            "source_tensors": list(self.source_tensors),
            "transform": self.transform,
            "scope": self.scope,
            "layer_indices": list(self.layer_indices),
            "local_shape": list(self.local_shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "extra_metadata_bytes": self.extra_metadata_bytes,
            "retains_source_tensors": self.retains_source_tensors,
            "alias_of": self.alias_of,
            "lifetime": self.lifetime,
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _RuntimeQuantPlanFields:
    checkpoint_digest: str
    stack_id: str
    port_abis: tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...] = ()
    packed_groups: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    kv_cache_abi: tuple[CacheStateABI, ...] = ()
    index_cache_abi: tuple[CacheStateABI, ...] = ()
    recurrent_state_abi: tuple[CacheStateABI, ...] = ()
    prepared_weights: tuple[PreparedWeightSpec, ...] = ()
    dispositions: tuple[tuple[str, str, str], ...] = ()
    provenance: CheckpointOrigin = "verified_checkpoint_descriptor"
    expected_plan_digest: InitVar[str] = ""
    plan_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class RuntimeQuantPlan(_RuntimeQuantPlanFields):
    """Stack-instantiated per-port execution ABI, typed cache ABIs, and prepared weights."""

    def __init__(
        self,
        checkpoint_digest: str,
        stack_id: str,
        port_abis: tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...] = (),
        packed_groups: tuple[tuple[str, tuple[str, ...], str], ...] = (),
        kv_cache_abi: tuple[CacheStateABI, ...] = (),
        index_cache_abi: tuple[CacheStateABI, ...] = (),
        recurrent_state_abi: tuple[CacheStateABI, ...] = (),
        prepared_weights: tuple[PreparedWeightSpec, ...] = (),
        dispositions: tuple[tuple[str, str, str], ...] = (),
        provenance: CheckpointOrigin = "verified_checkpoint_descriptor",
        expected_plan_digest: str = "",
        *,
        plan_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "runtime_quant_plan_stack_id_required")
        if not isinstance(checkpoint_digest, str):
            raise ModelingError("runtime_quant_plan_checkpoint_digest_invalid")
        if provenance not in CHECKPOINT_ORIGINS:
            raise ModelingError(f"runtime_quant_plan_provenance_invalid:{provenance!r}")
        ports: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
        for entry in port_abis:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ModelingError("runtime_quant_plan_port_entry_invalid")
            coord, abi = entry
            if (
                not isinstance(coord, (tuple, list))
                or len(coord) != 3
                or not isinstance(abi, TensorPrecisionABI)
            ):
                raise ModelingError("runtime_quant_plan_port_abi_invalid")
            ports.append(((str(coord[0]), _nonneg_int(coord[1], "port_layer_invalid"), str(coord[2])), abi))
        port_abis = tuple(ports)
        kv_cache_abi = tuple(kv_cache_abi)
        index_cache_abi = tuple(index_cache_abi)
        recurrent_state_abi = tuple(recurrent_state_abi)
        for field_name, items in (
            ("kv_cache_abi", kv_cache_abi),
            ("index_cache_abi", index_cache_abi),
            ("recurrent_state_abi", recurrent_state_abi),
        ):
            if not all(isinstance(item, CacheStateABI) for item in items):
                raise ModelingError(f"runtime_quant_plan_{field_name}_must_be_typed_cache_state_abi")
        seen_owners: set[str] = set()
        for cache_abi in (*kv_cache_abi, *index_cache_abi, *recurrent_state_abi):
            if cache_abi.producer_key in seen_owners:
                raise ModelingError(f"runtime_quant_plan_duplicate_cache_owner:{cache_abi.producer_key}")
            seen_owners.add(cache_abi.producer_key)
        prepared = tuple(prepared_weights)
        if not all(isinstance(item, PreparedWeightSpec) for item in prepared):
            raise ModelingError("runtime_quant_plan_prepared_weights_invalid")
        prepared_weights = prepared
        packed_groups = tuple((str(name), tuple(str(r) for r in roles), str(sig)) for name, roles, sig in packed_groups)
        dispositions = tuple((str(a), str(b), str(c)) for a, b, c in dispositions)
        digest = _sha256_payload({
            "checkpoint_digest": checkpoint_digest,
            "stack_id": stack_id,
            "port_abis": [[list(coord), abi.abi_signature] for coord, abi in port_abis],
            "packed_groups": [[n, list(r), s] for n, r, s in packed_groups],
            "kv_cache_abi": [item.digest() for item in kv_cache_abi],
            "index_cache_abi": [item.digest() for item in index_cache_abi],
            "recurrent_state_abi": [item.digest() for item in recurrent_state_abi],
            "prepared_weights": [item.to_dict() for item in prepared_weights],
            "dispositions": project_json(dispositions),
            "provenance": provenance,
        })
        if expected_plan_digest and expected_plan_digest != digest:
            raise ModelingError("runtime_quant_plan_digest_mismatch")
        plan_digest = digest
        _RuntimeQuantPlanFields.__init__(
            self,
            checkpoint_digest=checkpoint_digest, stack_id=stack_id, port_abis=port_abis,
            packed_groups=packed_groups, kv_cache_abi=kv_cache_abi, index_cache_abi=index_cache_abi,
            recurrent_state_abi=recurrent_state_abi, prepared_weights=prepared_weights,
            dispositions=dispositions, provenance=provenance, plan_digest=plan_digest,
        )

    def all_cache_abis(self) -> tuple[CacheStateABI, ...]:
        return (*self.kv_cache_abi, *self.index_cache_abi, *self.recurrent_state_abi)

    def cache_abi_for(self, producer_key: str) -> LookupResult[CacheStateABI]:
        for abi in self.all_cache_abis():
            if abi.producer_key == producer_key:
                return LookupResult.hit(abi)
        return LookupResult.miss()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "checkpoint_digest": encode(self.checkpoint_digest),
            "stack_id": encode(self.stack_id),
            "port_abis": encode(self.port_abis),
            "packed_groups": encode(self.packed_groups),
            "kv_cache_abi": encode(self.kv_cache_abi),
            "index_cache_abi": encode(self.index_cache_abi),
            "recurrent_state_abi": encode(self.recurrent_state_abi),
            "prepared_weights": encode(self.prepared_weights),
            "dispositions": encode(self.dispositions),
            "provenance": encode(self.provenance),
            "plan_digest": encode(self.plan_digest),
        }



_DEFAULT_KV_BLOCK_SIZE = 128
_MX_BLOCK_ELEMENTS = 32
_MX_KV_SCALE_VALUES_PER_GROUP = 2
_MX_KV_NZ_DIM_FRAG = 32
_MX_K_SCALE_NZ_TOKEN_FRAG = 16
_MX_V_SCALE_NZ_DIM_FRAG = 16
_FP8_BLOCK_ELEMENTS = 128
_INT4_GROUP_ELEMENTS = 128
_MLA_SCALE_GROUP_SIZE = 128
_FP32_SCALE_BYTES = 4
_E8M0_SCALE_BYTES = 1
_DEFAULT_CONV_KERNEL_SIZE = 4
_DEFAULT_LINEAR_HEAD_DIM = 128
_MIN_CONV_KERNEL_SIZE = 2
_LINEAR_ATTENTION_KINDS = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})


_SYNTHETIC_PRESET_ROLE_TAGS: dict[str, tuple[str, str]] = {
    "MXFP4_ROUTED_ONLY": ("FLOAT", "W4A8_MXFP"),
    "MXFP8_MXFP4": ("W8A8_MXFP8", "W4A8_MXFP"),
    "W4A8_MXFP": ("W8A8_MXFP8", "W4A8_MXFP"),
    "W4A8": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W4A8_DYNAMIC": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W8A8_MIX": ("W8A8_MIX", "W8A8_DYNAMIC"),
}
_DIRECT_PRESET_DENSE_TAGS: dict[str, str] = {
    "MXFP4_ROUTED_ONLY": "FLOAT",
    "MXFP8_MXFP4": "W8A8_MXFP8",
}


def resolve_synthetic_preset_tag(preset: str, *, is_routed_expert: bool) -> str:
    """Resolve a model-level synthetic preset name into its per-tensor tag."""
    raw = str(preset or "").strip()
    if not raw:
        return "FLOAT"
    upper = raw.upper().replace("-", "_")
    pair = _SYNTHETIC_PRESET_ROLE_TAGS.get(upper)
    if pair is not None:
        return pair[1] if is_routed_expert else pair[0]
    return raw


def resolve_checkpoint_tensor_abi(
    raw_tag: str,
    native_dtype: str,
    rule: Slot[TensorQuantRule] = EMPTY_SLOT,
    *,
    role: str = "",
    is_routed_expert: Slot[bool] = EMPTY_SLOT,
) -> TensorPrecisionABI:
    """Resolve a checkpoint's physical declarations and role-dependent quantizer."""
    upper = (raw_tag or "").strip().upper().replace("-", "_")
    if is_routed_expert.present and is_routed_expert.value is False and upper in _DIRECT_PRESET_DENSE_TAGS:
        upper = _DIRECT_PRESET_DENSE_TAGS[upper]
    abi = _tensor_abi_for_tag(upper, native_dtype, role)
    if not rule.present:
        return abi
    quant_rule = rule.value
    weight = quant_rule.weight_dtype or abi.weight_dtype
    activation = quant_rule.activation_dtype or abi.input_dtype
    scale = quant_rule.scale_dtype or abi.weight_scale_dtype
    block = quant_rule.group_size or abi.weight_block
    return replace(
        abi, weight_dtype=weight, input_dtype=activation,
        compute_dtype=(activation if abi.compute_dtype == abi.input_dtype else abi.compute_dtype),
        weight_block=block, weight_scale_dtype=scale,
        weight_scale_bytes=int(dtype_bytes(scale)) if scale and scale != "none" else 0,
        act_group_size=block[-1] if block and abi.act_group_size else abi.act_group_size,
        act_scale_dtype=scale if abi.act_scale_dtype else "",
    )


def _tensor_abi_for_tag(upper: str, native_dtype: str, role: str) -> TensorPrecisionABI:
    dense = {"": native_dtype, "NONE": native_dtype, "FLOAT": native_dtype, "BF16": "bf16", "BFLOAT16": "bf16",
             "FP16": "fp16", "FLOAT16": "fp16", "FP32": "fp32", "FLOAT32": "fp32"}
    if upper in dense:
        dtype = dense[upper]
        return TensorPrecisionABI("dense", dtype, dtype, dtype, dtype)
    if upper in {"W4A4", "W4A4_DYNAMIC"}:
        return TensorPrecisionABI(
            "w4a4_laos", "int4", "int4", native_dtype, "int4", accum_dtype="int32",
            weight_scale_dtype="fp32", weight_scale_bytes=_FP32_SCALE_BYTES,
            weight_offset_dtype="fp32", weight_layout="INT4PACK", act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token", explicit_cast_on_exit=native_dtype,
        )
    if upper in {"W8A8_MXFP8", "W8A8_MXFP", "W8A8_MXFP8_MXFP8", "MXFP8", "MXFP8_DYNAMIC"}:
        blk = (1, _MX_BLOCK_ELEMENTS)
        return TensorPrecisionABI(
            linear_method="mx_fp8", activation_quant_mode="dynamic_mx32",
            input_dtype="fp8_e4m3",
            weight_dtype="fp8_e4m3",
            output_dtype=native_dtype,
            compute_dtype="fp8_e4m3",
            accum_dtype="fp32",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=_E8M0_SCALE_BYTES,
            act_group_size=blk[-1],
            act_scale_dtype="e8m0",
            act_scale_pack="2",
        )
    if upper in {
        "W4A8_MXFP", "W4A8_MXFP4", "W4A8_MXFP4_DYNAMIC", "W4A8_MXFP4_MXFP8",
        "W4A4_MXFP", "W4A4_MXFP4", "W4A4_MXFP4_MXFP4",
        "W4A4F4_DAOS", "MXFP4", "MXFP4_W4A4", "MXFP4_ROUTED_ONLY", "MXFP4_ALL",
        "MXFP8_MXFP4", "FP4", "QUARK_MXFP4", "QUANT_FOUR_OVER_SIX",
    }:
        blk = (1, _MX_BLOCK_ELEMENTS)
        if "A8" in upper or upper in {
            "MXFP4", "MXFP4_ROUTED_ONLY", "MXFP4_ALL", "MXFP8_MXFP4", "QUARK_MXFP4",
        }:
            act = "fp8_e4m3"
        else:
            act = "fp4_e2m1"
        return TensorPrecisionABI(
            linear_method="mx_fp4", activation_quant_mode="dynamic_mx32",
            input_dtype=act,
            weight_dtype="fp4_e2m1",
            output_dtype=native_dtype,
            compute_dtype="fp4_e2m1",
            accum_dtype="fp32",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=_E8M0_SCALE_BYTES,
            act_group_size=blk[-1],
            act_scale_dtype="e8m0",
            act_scale_pack="2",
        )
    if upper in {"W8A8_FP8", "FP8", "FP8_DYNAMIC", "FP8_E4M3", "FP8_E5M2", "FP8_BLOCK", "QUARK_FP8"}:
        dtype = "fp8_e5m2" if upper == "FP8_E5M2" else "fp8_e4m3"
        return TensorPrecisionABI(
            "fp8", dtype, dtype, native_dtype, dtype,
            weight_block=(_FP8_BLOCK_ELEMENTS, _FP8_BLOCK_ELEMENTS),
            weight_scale_dtype="fp32", weight_scale_bytes=_FP32_SCALE_BYTES,
            act_group_size=_FP8_BLOCK_ELEMENTS, act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token",
        )
    if upper in {"W8A8", "W8A8_INT8", "W8A8_DYNAMIC", "W8A8_MIX", "W8A8_PDMIX",
                 "INT8", "INT8_DYNAMIC", "INT8_SYM", "QUARK_INT8"}:
        dynamic = upper in {"W8A8_DYNAMIC", "W8A8_INT8", "INT8_DYNAMIC", "INT8_SYM"}
        mode: ActivationQuantMode = "dynamic_per_token" if dynamic else "static_per_tensor"
        if upper in {"W8A8_MIX", "W8A8_PDMIX"}:
            mix_modes: dict[str, ActivationQuantMode] = {
                "pd_decode": "static_per_tensor",
                "pd_prefill": "dynamic_per_token",
            }
            resolved_mode = mix_modes.get(role)
            mode = resolved_mode if resolved_mode is not None else "pd_mixed"
        return TensorPrecisionABI(
            linear_method="w8a8", activation_quant_mode=mode,
            input_dtype="int8",
            weight_dtype="int8",
            output_dtype=native_dtype,
            compute_dtype="int8",
            accum_dtype="int32",
            weight_scale_dtype="fp32",
            weight_scale_bytes=_FP32_SCALE_BYTES,
            act_scale_dtype="fp32",
        )
    if upper in {"W4A8", "W4A8_DYNAMIC", "W4A8_COMPRESSED"}:
        return TensorPrecisionABI(
            linear_method="w4a8", activation_quant_mode="dynamic_per_token",
            input_dtype="int8",
            weight_dtype="int4",
            output_dtype=native_dtype,
            compute_dtype="int8",
            accum_dtype="int32",
            weight_scale_dtype="fp32",
            weight_scale_bytes=_FP32_SCALE_BYTES,
            act_scale_dtype="fp32",
        )
    if upper in {"W4A16", "W4A16_DYNAMIC", "INT4", "AWQ", "GPTQ", "W4A16_AWQ", "W4A16_GPTQ",
                 "W4A16_COMPRESSED", "COMPRESSED_TENSORS_W4A16",
                 "W8A16", "W8A16_DYNAMIC", "W8A16_AWQ", "W8A16_GPTQ"}:
        is_int8 = upper.startswith("W8A16")
        return TensorPrecisionABI(
            linear_method="w8a16" if is_int8 else "w4a16",
            input_dtype=native_dtype,
            weight_dtype="int8" if is_int8 else "int4",
            output_dtype=native_dtype,
            compute_dtype=native_dtype,
            accum_dtype="fp32",
            weight_block=(1, _INT4_GROUP_ELEMENTS),
            weight_scale_dtype=native_dtype,
            weight_scale_bytes=int(dtype_bytes(native_dtype)),
        )
    raise ModelingError(f"unknown_checkpoint_quant_tag:{upper}")
