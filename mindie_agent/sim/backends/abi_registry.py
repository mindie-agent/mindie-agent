# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Authoritative SHA-256-verified ProbedAbiRegistry for CANN and non-CANN ops.

[Role] Load sealed per-SoC ABI matrices and pinned stack catalogs
  covering BOTH CANN-package backends (``cann_aclnn``, ``hccl_mc2``) AND non-CANN
  backends (``ascend_custom_ops``, ``triton``, ``torch_npu``, ``catlass``,
  ``third_party_wheel``), verify SHA-256 seals and 4-field ``SourceRef`` provenance,
  and decide deterministic ``AbiSupportVerdict`` admissibility with zero fake fallbacks.
[Invariants]
  * Every loaded catalog snapshot passes ``AbiCatalogSnapshot.verify_seal`` against
    ``data/abi/abi_schema_manifest.json``.
  * Joint operand/output tuple checks forbid Cartesian dtype/layout/quant leakage.
  * Zero default-admit fallbacks, zero runtime uncalibrated states, zero model-name
    branches (AG014-clean), and fail-fast on ambiguous multi-entry matches.
[Timeouts & Locks] Bounded local JSON reads (<= 8 MiB per catalog). A lock serializes publication of the live registry.
  No subprocesses or device calls.
[Side-Effect Policy] Packaged JSON inspection and in-process publication of sealed revisions.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Protocol, TypeVar

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.cann_abi import (
    CANN_VERSION_TIMELINE,
    CannVersionSpec,
    parse_cann_version,
)
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPort,
    DeclaredLaunchPortContract,
    parse_declared_launch_port,
    parse_soc_arch,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.abi import (
    ABI_BACKEND_KINDS,
    ABI_CATALOG_SCHEMA,
    ABI_MATRIX_SCHEMA,
    HARDWARE_USABLE_ABI_BACKENDS,
    MANIFEST_ENTRY_TRACKS,
    MODEL_SCOPES,
    RANK_PLACEMENTS,
    SOC_ARCHS,
    TUPLE_CORE_TYPES,
    AbiCatalogSnapshot,
    AbiQueryKey,
    AbiShapeConstraints,
    AbiSupportVerdict,
    AbiVerdictStatus,
    DeclaredCoreType,
    OperandPortSig,
    ProbedAbiEntry,
    SocArch,
    TupleCoreType,
    decode_abi_wire,
    validate_soc_arch,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    parse_json,
    wire_array,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.stack_contracts import (
    ManifestBinding,
    StackTrack,
    StackTrackSpec,
)

_MAX_ABI_DOC_BYTES = 8 * 1024 * 1024
_DEFAULT_MANIFEST_FILENAME = "abi_schema_manifest.json"
_STACK_PASS_ALIASES = {
    "norm_quant_fusion": "norm_quant",
    "mla_prolog_v3_fusion": "mla_prolog_v3",
    "qkv_norm_rope_triton": "qkv_norm_rope",
    "unit_offset_rmsnorm_prefold": "unit_offset_rmsnorm",
    "fp32_residual_norm_fusion": "fp32_residual_norm",
    "mm_reduce_scatter_fusion": "tp_mc2_overlap",
    "quantized_allreduce_a2": "quantized_allreduce",
}
_DTYPE_ALIASES: dict[str, str] = {
    "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "float8_e4m3fn": "fp8_e4m3fn",
    "hifloat8": "hifloat8",
    "hifp8": "hifloat8",
    "hif8": "hifloat8",
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float": "fp32",
    "fp4": "fp4_e2m1",
    "mxfp4": "fp4_e2m1",
    "fp4_e2m1": "fp4_e2m1",
}
_FP4_DTYPES = frozenset({"fp4_e2m1", "fp4", "mxfp4"})
_SPARSE_FLASH_MLA_IDS = frozenset({"SparseFlashMla", cann_symbols.SparseFlashMla})
_MOE_ACT_AND_MUL_ABIS = frozenset({
    cann_symbols.GroupedMatmulSwigluQuant,
    cann_symbols.GroupedMatmulSwigluQuantV2,
    cann_symbols.DequantSwigluQuant,
    cann_symbols.SwiGluQuant,
    cann_symbols.DequantSituQuant,
    cann_symbols.ClippedSwiglu,
    cann_symbols.MegaMoe,
    "dispatch_ffn_combine",
})
_PORT_SPEC_FIELDS_MAX = 6
_EVEN_DIVISOR = 2
_ANTIQUANT_GROUP_ALIGNMENT = 32
_PAIR_LEN = 2
_FRACTAL_NZ_CUBE_ROWS = 16
_FRACTAL_NZ_C0_1B = 32
_FRACTAL_NZ_C0_2B = 16
_FRACTAL_NZ_C0_4B = 8
_FRACTAL_NZ_C0_4BIT = 64
_FRACTAL_NZ_C0_BY_DTYPE: dict[str, tuple[int, ...]] = {
    "int8": (_FRACTAL_NZ_C0_1B,),
    "uint8": (_FRACTAL_NZ_C0_1B,),
    "fp8": (_FRACTAL_NZ_C0_1B,),
    "fp8_e4m3": (_FRACTAL_NZ_C0_1B,),
    "fp8_e4m3fn": (_FRACTAL_NZ_C0_1B,),
    "fp8_e5m2": (_FRACTAL_NZ_C0_1B,),
    "hifloat8": (_FRACTAL_NZ_C0_1B,),
    "fp16": (_FRACTAL_NZ_C0_2B,),
    "bf16": (_FRACTAL_NZ_C0_2B,),
    "int16": (_FRACTAL_NZ_C0_2B,),
    "uint16": (_FRACTAL_NZ_C0_2B,),
    "fp32": (_FRACTAL_NZ_C0_4B,),
    "int32": (_FRACTAL_NZ_C0_4B,),
    "uint32": (_FRACTAL_NZ_C0_4B,),
    "int4": (_FRACTAL_NZ_C0_1B, _FRACTAL_NZ_C0_4BIT),
    "int4_x2": (_FRACTAL_NZ_C0_1B, _FRACTAL_NZ_C0_4BIT),
    "fp4_e2m1": (_FRACTAL_NZ_C0_1B, _FRACTAL_NZ_C0_4BIT),
}
_SHAPE_CONSTRAINT_KEYS = frozenset({
    "k_min",
    "k_max_exclusive",
    "n_max_inclusive",
    "require_even_n",
    "require_even_k_for_fp4",
    "require_even_n_for_fp4_transb",
    "require_m_divisible_by_ws",
    "max_comm_bytes_formula",
    "hidden_allowed_set",
    "hidden_range",
    "hidden_divisibility",
    "inter_min",
    "inter_max",
    "inter_divisibility",
    "topk_range",
    "max_shared_experts_per_rank",
    "head_dim_allowed_set",
    "rope_dim_allowed_set",
    "kv_heads_allowed_set",
    "max_experts",
    "required_layout_b",
    "allow_ungated_activation",
    "last_axis_divisibility",
    "rank_range",
})
_PERM_3D_TABLE: dict[int, tuple[int, int, int]] = {
    12: (0, 1, 2),
    21: (0, 2, 1),
    102: (1, 0, 2),
    120: (1, 2, 0),
    201: (2, 0, 1),
    210: (2, 1, 0),
}
_DEFAULT_PERM_X: tuple[int, int, int] = (0, 1, 2)
_TRANSPOSED_PERM_X: tuple[int, int, int] = (0, 2, 1)
_DEFAULT_PERM_Y: tuple[int, int, int] = (1, 0, 2)
_VALID_TBMM_PERM_X1 = frozenset({(0, 1, 2), (1, 0, 2), (0, 2, 1)})
_VALID_TBMM_PERM_X2 = frozenset({(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0)})
_VALID_TBMM_PERM_Y = frozenset({(1, 0, 2), (0, 1, 2)})
_TBMM_BATCH_CENTERED_X2 = frozenset({(1, 0, 2), (1, 2, 0)})
_RANK_4D = 4
_RANK_5D = 5
_UINT32_MAX = (1 << 32) - 1
_MX_BLOCK_SIZE = 32
_MX_SCALE_ALIGN = 2
_DUAL_LEVEL_MX_SCALE1_BLOCK = 512
_KV_COMPRESS_MIN_ARCH22 = 608
_KV_COMPRESS_MIN_ARCH35 = 584
_MQSMLA_QUANT_RECORD_DIMS: dict[str, int] = {
    "packed_kv_608": 608,
    "packed_kv_584": 584,
    "int8_csa_608": 608,
    "tq4_ori": 512,
    "tq4_cmp": 258,
}
_MQSMLA_MIN_LOCAL_HEADS = 64
_MQSMLA_HEAD_ALIGNMENT = 16
_REJECTION_PREFIX_PRIORITY: tuple[tuple[str, int], ...] = (
    ("rejected_build_revision_mismatch:", 8),
    ("rejected_sku_mismatch:", 7),
    ("rejected_unmerged_pr:", 6),
    ("rejected_missing_pass:", 6),
    ("rejected_shape_or_align:", 5),
    ("rejected_rank_domain:", 4),
    ("rejected_dtype:bias_", 3),
    ("rejected_dtype:activation=", 3),
    ("rejected_dtype:output_tuple_mismatch:", 2),
    ("rejected_dtype:operand_tuple_mismatch:", 1),
)


_cache_equivalent_skus: Callable[
    [Callable[[str], frozenset[str]]], Callable[[str], frozenset[str]],
] = lru_cache(maxsize=8)


def equivalent_skus_for_arch(device_arch: str) -> frozenset[str]:
    """Return documented SKU aliases from the immutable packaged hardware profiles."""
    return _packaged_equivalent_skus(_norm_arch(device_arch))


@_cache_equivalent_skus
def _packaged_equivalent_skus(arch: str) -> frozenset[str]:
    from .ascend import profiles as ascend_profiles

    return frozenset(
        str(sku).strip().lower()
        for sku, prof in ascend_profiles().items()
        if str(prof.get("architecture") or "").strip().upper() == arch
    )


def pinned_abi_version(device_arch: str) -> str:
    """Return the sealed catalog ``stack_or_cann_version`` pinned for ``device_arch``."""
    return default_abi_registry().get_snapshot(device_arch).stack_or_cann_version


def default_sku_for_arch(device_arch: str) -> str:
    """Return the sealed catalog reference ``sku_id`` pinned for ``device_arch``."""
    return default_abi_registry().get_snapshot(device_arch).sku_id.lower()


def _norm_dtype(dtype: str) -> str:
    low = str(dtype or "").strip().lower()
    return _DTYPE_ALIASES.get(low, low)


def _norm_arch(arch: str) -> SocArch:
    try:
        return parse_soc_arch(arch)
    except ModelingError as exc:
        raise ModelingError(f"abi_registry_unknown_arch:{arch!r}") from exc


def _wire_arch(value: JsonValue) -> SocArch:
    if not isinstance(value, str):
        raise ModelingError(f"abi_invalid_arch:{value!r}")
    return validate_soc_arch(value, "abi_invalid_arch")


def _read_abi_json(path: Path, label: str) -> JsonObject:
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_ABI_DOC_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"abi_{label}_read_failed:{path.name}") from exc
    if len(raw) > _MAX_ABI_DOC_BYTES:
        raise ModelingError(f"abi_{label}_too_large:{path.name}")
    try:
        data = parse_json(raw)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ModelingError(f"abi_{label}_json_invalid:{path.name}") from exc
    if not isinstance(data, dict):
        raise ModelingError(f"abi_{label}_mapping_required:{path.name}")
    return data


def default_abi_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "_data" / "abi"


_Label = TypeVar("_Label", bound=str)


def _literal(value: JsonValue, allowed: frozenset[_Label], error: str) -> _Label:
    for label in allowed:
        if label == value:
            return label
    raise ModelingError(error)


def _entry_text(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"abi_entry_text_invalid:{label}:{value!r}")
    return value


def _shape_int(raw: Mapping[str, JsonValue], key: str, default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"abi_shape_{key}_invalid:{value!r}")
    return value


def _parse_source_ref(raw: Mapping[str, JsonValue]) -> SourceRef:
    return SourceRef(
        repository=str(raw.get("repository", "")),
        revision=str(raw.get("revision", "")),
        relative_path=str(raw.get("relative_path", "")),
        source_sha256=str(raw.get("source_sha256", "")),
    )


def _req_bool(raw: Mapping[str, JsonValue], key: str, default: Slot[bool] = EMPTY_SLOT) -> bool:
    if key not in raw:
        if not default.present:
            raise ModelingError(f"abi_bool_field_missing:{key}")
        return default.value
    val = raw[key]
    if not isinstance(val, bool):
        raise ModelingError(f"abi_bool_field_invalid:{key}:{val!r}")
    return val


def _parse_int_set(raw: Mapping[str, JsonValue], key: str) -> frozenset[int]:
    val = wire_array(raw.get(key, []), f"abi_shape_{key}_invalid")
    items: list[int] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ModelingError(f"abi_shape_{key}_invalid:{item!r}")
        items.append(item)
    return frozenset(items)


def _parse_int_pair(raw: Mapping[str, JsonValue], key: str) -> tuple[int, int]:
    val = wire_array(raw.get(key, [0, 0]), f"abi_shape_{key}_invalid")
    if len(val) != _PAIR_LEN:
        raise ModelingError(f"abi_shape_{key}_invalid:{val!r}")
    a, b = val[0], val[1]
    if isinstance(a, bool) or not isinstance(a, int) or isinstance(b, bool) or not isinstance(b, int):
        raise ModelingError(f"abi_shape_{key}_invalid:{val!r}")
    return (a, b)


def _parse_shape_constraints(raw: Mapping[str, JsonValue]) -> AbiShapeConstraints:
    extra = sorted(set(raw) - _SHAPE_CONSTRAINT_KEYS)
    if extra:
        raise ModelingError(f"abi_shape_unknown_keys:{extra}")
    return AbiShapeConstraints.create(
        k_min=_shape_int(raw, "k_min", 0),
        k_max_exclusive=_shape_int(raw, "k_max_exclusive", 0),
        n_max_inclusive=_shape_int(raw, "n_max_inclusive", 0),
        require_even_n=_req_bool(raw, "require_even_n", Slot.of(False)),
        require_even_k_for_fp4=_req_bool(raw, "require_even_k_for_fp4", Slot.of(False)),
        require_even_n_for_fp4_transb=_req_bool(raw, "require_even_n_for_fp4_transb", Slot.of(False)),
        require_m_divisible_by_ws=_req_bool(raw, "require_m_divisible_by_ws", Slot.of(False)),
        max_comm_bytes_formula=str(raw.get("max_comm_bytes_formula", "none")),
        hidden_allowed_set=_parse_int_set(raw, "hidden_allowed_set"),
        hidden_range=_parse_int_pair(raw, "hidden_range"),
        hidden_divisibility=_shape_int(raw, "hidden_divisibility", 0),
        inter_min=_shape_int(raw, "inter_min", 0),
        inter_max=_shape_int(raw, "inter_max", 0),
        inter_divisibility=_shape_int(raw, "inter_divisibility", 0),
        topk_range=_parse_int_pair(raw, "topk_range"),
        max_shared_experts_per_rank=_shape_int(raw, "max_shared_experts_per_rank", -1),
        head_dim_allowed_set=_parse_int_set(raw, "head_dim_allowed_set"),
        rope_dim_allowed_set=_parse_int_set(raw, "rope_dim_allowed_set"),
        kv_heads_allowed_set=_parse_int_set(raw, "kv_heads_allowed_set"),
        max_experts=_shape_int(raw, "max_experts", 0),
        required_layout_b=str(raw.get("required_layout_b", "")),
        allow_ungated_activation=_req_bool(raw, "allow_ungated_activation", Slot.of(True)),
        last_axis_divisibility=_shape_int(raw, "last_axis_divisibility", 0),
        rank_range=_parse_int_pair(raw, "rank_range"),
    )


def _parse_version_window(
    raw: Mapping[str, JsonValue],
) -> tuple[Slot[CannVersionSpec], Slot[CannVersionSpec], tuple[CannVersionSpec, ...], Slot[str]]:
    stamps = raw["verified_cann_versions"]
    provider = raw["optional_provider_pkg"]
    if not isinstance(stamps, list) or (not is_wire_null(provider) and not isinstance(provider, str)):
        raise ModelingError(f"abi_entry_invalid_version_metadata:{raw['entry_id']}")
    maximum = raw["max_cann_version"]
    return (
        Slot.of(parse_cann_version(_entry_text(raw["min_cann_version"], "min_cann_version"))),
        Slot.of(parse_cann_version(_entry_text(maximum, "max_cann_version"))) if not is_wire_null(maximum) else EMPTY_SLOT,
        tuple(parse_cann_version(_entry_text(version, "verified_cann_versions")) for version in stamps),
        Slot.of(provider) if isinstance(provider, str) else EMPTY_SLOT,
    )


def _parse_dtype_rows(raw: JsonValue, key: str) -> tuple[tuple[str, ...], ...]:
    reason = f"abi_entry_{key}_invalid"
    return tuple(tuple(str(token) for token in wire_array(row, reason)) for row in wire_array(raw, reason))


def _parse_launch_ports(raw: JsonValue, code: str) -> Slot[DeclaredLaunchPortContract]:
    if is_wire_null(raw):
        return EMPTY_SLOT
    obj = wire_mapping(raw, code)
    if "inputs" not in obj or "outputs" not in obj:
        raise ModelingError(f"{code}_keys")
    ins = tuple(parse_declared_launch_port(str(t)) for t in wire_array(obj["inputs"], f"{code}_inputs"))
    outs = tuple(parse_declared_launch_port(str(t)) for t in wire_array(obj["outputs"], f"{code}_outputs"))
    if not ins or not outs:
        raise ModelingError(f"{code}_empty")
    return Slot.of(DeclaredLaunchPortContract(ins, outs))


def _parse_entry(raw: Mapping[str, JsonValue], *, versioned: bool) -> ProbedAbiEntry:
    raw = decode_abi_wire(raw)
    minimum, maximum, stamps, provider = _parse_version_window(raw) if versioned else (EMPTY_SLOT, EMPTY_SLOT, (), EMPTY_SLOT)
    return ProbedAbiEntry.create(
        entry_id=str(raw["entry_id"]),
        abi_id=str(raw["abi_id"]),
        available_on_device=_req_bool(raw, "available_on_device"),
        backend_kind=_literal(raw["backend_kind"], ABI_BACKEND_KINDS, "abi_entry_backend_invalid"),
        symbol_or_kernel=str(raw["symbol_or_kernel"]),
        device_arch=_wire_arch(raw["device_arch"]),
        stack_or_cann_version=str(raw["stack_or_cann_version"]),
        role=str(raw["role"]),
        dtype_tuple=_parse_dtype_rows(raw["dtype_tuple"], "dtype_tuple"),
        shape_constraints=_parse_shape_constraints(wire_mapping(raw["shape_constraints"], "abi_shape_constraints_mapping_required")),
        source_ref=_parse_source_ref(wire_mapping(raw["source_ref"], "abi_source_ref_mapping_required")),
        graph_motif=str(raw.get("graph_motif", "")),
        upstream_track=_literal(raw.get("upstream_track", "merged"), MANIFEST_ENTRY_TRACKS, "abi_entry_track_invalid"),
        required_stack_pass_id=_entry_text(raw["required_stack_pass_id"], "required_stack_pass_id") if "required_stack_pass_id" in raw else "",
        required_mechanism_id=_entry_text(raw["required_mechanism_id"], "required_mechanism_id") if "required_mechanism_id" in raw else "",
        upstream_ref=str(raw.get("upstream_ref", "")),
        op_plugin_ref=str(raw.get("op_plugin_ref", "")),
        cann_check_params_ref=str(raw.get("cann_check_params_ref", "")),
        device_kernel_expansion=tuple(
            str(k) for k in wire_array(raw.get("device_kernel_expansion", []), "abi_entry_kernel_expansion_invalid")
        ),
        allowed_output_tuples=_parse_dtype_rows(raw.get("allowed_output_tuples", []), "allowed_output_tuples"),
        allowed_rank_placements=frozenset(
            _literal(p, RANK_PLACEMENTS, "abi_entry_rank_placement_invalid")
            for p in wire_array(raw.get("allowed_rank_placements", ["local"]), "abi_entry_rank_placements_invalid")
        ),
        allowed_world_sizes=frozenset(
            wire_integer(w, "abi_entry_world_size_invalid")
            for w in wire_array(raw.get("allowed_world_sizes", [1]), "abi_entry_world_sizes_invalid")
        ),
        allowed_activations=frozenset(
            str(a) for a in wire_array(raw.get("allowed_activations", ["none"]), "abi_entry_activations_invalid")
        ),
        allowed_model_scopes=frozenset(
            _literal(s, MODEL_SCOPES, "abi_entry_model_scope_invalid")
            for s in wire_array(raw.get("allowed_model_scopes", ["target", "draft"]), "abi_entry_model_scopes_invalid")
        ),
        allow_bias=_req_bool(raw, "allow_bias", Slot.of(True)),
        require_no_bias=_req_bool(raw, "require_no_bias", Slot.of(False)),
        require_bias=_req_bool(raw, "require_bias", Slot.of(False)),
        probe_signature_sha256=str(raw.get("probe_signature_sha256", "")),
        probe_domain_note=str(raw.get("probe_domain_note", "")),
        min_cann_version=minimum,
        max_cann_version=maximum,
        verified_cann_versions=stamps,
        optional_provider_pkg=provider,
        tuple_core_types=tuple(
            _literal(ct, TUPLE_CORE_TYPES, "abi_entry_tuple_core_type_invalid")
            for ct in (wire_array(raw["tuple_core_types"], "abi_entry_tuple_core_types_invalid") if "tuple_core_types" in raw else ())
        ),
        launch_ports=_parse_launch_ports(raw["launch_ports"], "abi_entry_launch_ports_invalid") if "launch_ports" in raw else EMPTY_SLOT,
        tuple_launch_ports=tuple(_parse_launch_ports(i, "abi_entry_tuple_launch_ports_invalid") for i in (wire_array(raw["tuple_launch_ports"], "abi_entry_tuple_launch_ports_invalid") if "tuple_launch_ports" in raw else ())),
    )


def parse_abi_snapshot(raw: Mapping[str, JsonValue]) -> AbiCatalogSnapshot:
    """Deserialize and seal-verify one ``AbiCatalogSnapshot`` document."""
    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list):
        raise ModelingError("abi_catalog_entries_list_required")
    schema = raw.get("schema_version", ABI_CATALOG_SCHEMA)
    entries = tuple(_parse_entry(wire_mapping(item, "abi_entry_mapping_required"), versioned=schema == ABI_MATRIX_SCHEMA) for item in raw_entries)
    declared_sha = str(raw.get("payload_sha256", ""))
    snapshot = AbiCatalogSnapshot.create(
        device_arch=_wire_arch(raw["device_arch"]),
        sku_id=str(raw["sku_id"]),
        stack_or_cann_version=str(raw["stack_or_cann_version"]),
        entries=entries,
        schema_version=_entry_text(schema, "schema_version"),
        payload_sha256=declared_sha,
    )
    snapshot.verify_seal(declared_sha)
    return snapshot


def load_abi_snapshots(abi_dir: Slot[Path] = EMPTY_SLOT) -> dict[str, AbiCatalogSnapshot]:
    """Load the per-SoC catalogs selected by the manifest's primary schema."""
    directory = abi_dir.value_or(default_abi_dir())
    manifest = _read_abi_json(directory / _DEFAULT_MANIFEST_FILENAME, "manifest")
    return _load_manifest_catalogs(directory, manifest)


def _load_manifest_catalogs(
    directory: Path, manifest: Mapping[str, JsonValue],
) -> dict[str, AbiCatalogSnapshot]:
    schema = manifest.get("schema")
    if schema not in (ABI_CATALOG_SCHEMA, ABI_MATRIX_SCHEMA):
        raise ModelingError(f"abi_manifest_schema_mismatch:{schema!r}")
    if schema == ABI_MATRIX_SCHEMA and manifest.get("cann_timeline") != dict(CANN_VERSION_TIMELINE):
        raise ModelingError("abi_manifest_cann_timeline_mismatch")
    pattern = str(manifest.get("arch_manifest_pattern", "cann93_shipping_abi_{arch}.json"))
    raw_arch_files = manifest.get("arch_files")
    arch_files = raw_arch_files if isinstance(raw_arch_files, dict) else {}
    sealed = manifest.get("sealed_sha256")
    if not isinstance(sealed, dict):
        raise ModelingError("abi_manifest_sealed_sha256_missing")
    snapshots: dict[str, AbiCatalogSnapshot] = {}
    for arch in wire_array(manifest.get("soc_archs", list(sorted(SOC_ARCHS))), "abi_manifest_archs_invalid"):
        arch_key = _norm_arch(_wire_arch(arch))
        expected_sha = str(sealed.get(arch_key, ""))
        rel_name = str(arch_files.get(arch_key) or pattern.format(arch=arch_key.lower()))
        if "/" in rel_name or "\\" in rel_name or rel_name in {"", ".", ".."}:
            raise ModelingError(f"abi_manifest_invalid_arch_file:{arch_key}:{rel_name!r}")
        snap_path = directory / rel_name
        snap = parse_abi_snapshot(_read_abi_json(snap_path, f"catalog_{arch_key.lower()}"))
        if snap.schema_version != schema:
            raise ModelingError(f"abi_manifest_catalog_schema_mismatch:{arch_key}:{snap.schema_version}")
        if snap.device_arch != arch_key:
            raise ModelingError(f"abi_catalog_arch_mismatch:{snap.device_arch}!={arch_key}")
        snap.verify_seal(expected_sha)
        snapshots[arch_key] = snap
    return snapshots


_MATMUL_ROLES = frozenset({
    "dense_matmul", "moe_grouped_matmul", "collective_gemm", "catlass_template",
})


def _match_port_token(token: str, port: OperandPortSig) -> bool:
    """Match a structured ``role:dtype:layout:quant:group:scale`` or plain dtype token."""
    parts = token.split(":")
    if len(parts) == 1:
        return _norm_dtype(parts[0]) == _norm_dtype(port.dtype)
    if len(parts) > _PORT_SPEC_FIELDS_MAX:
        return False
    # Fields: role, dtype, layout, quant_mode, group_shape, scale_dtype
    if parts[0] and port.role and parts[0].strip().lower() != port.role.strip().lower():
        return False
    if len(parts) >= 2 and parts[1] and _norm_dtype(parts[1]) != _norm_dtype(port.dtype):
        return False
    if len(parts) >= 3 and parts[2] and parts[2] != port.layout:
        return False
    if len(parts) >= 4 and parts[3] and parts[3].lower() != port.quant_mode.lower():
        return False
    if len(parts) >= 5 and parts[4]:
        expected_group = tuple(int(v) for v in parts[4].split("x") if v)
        if expected_group and expected_group != port.group_shape:
            return False
    return not (len(parts) >= 6 and parts[5] and _norm_dtype(parts[5]) != _norm_dtype(port.scale_dtype))


def _matches_port_row(spec_tuple: tuple[str, ...], ports: tuple[OperandPortSig, ...]) -> bool:
    if len(spec_tuple) != len(ports):
        return False
    return all(_match_port_token(tok, port) for tok, port in zip(spec_tuple, ports, strict=True))


def _matches_joint_io_signature(
    entry: ProbedAbiEntry,
    operands: tuple[OperandPortSig, ...],
    outputs: tuple[OperandPortSig, ...],
) -> tuple[bool, str]:
    """Match input AND output port tuples strictly 1:1 (zero Cartesian/broadcast leakage)."""
    in_rows = entry.dtype_tuple
    out_rows = entry.allowed_output_tuples
    if not out_rows:
        return False, f"rejected_dtype:missing_output_tuples:{entry.entry_id}"
    if len(out_rows) != len(in_rows):
        raise ModelingError(
            f"abi_registry_unpaired_io_tuples:{entry.entry_id}:in={len(in_rows)}!=out={len(out_rows)}"
        )
    matched_any_input = False
    for idx, in_spec in enumerate(in_rows):
        if not _matches_port_row(in_spec, operands):
            continue
        matched_any_input = True
        if _matches_port_row(out_rows[idx], outputs):
            return True, ""
    if not matched_any_input:
        return False, f"rejected_dtype:operand_tuple_mismatch:{entry.entry_id}"
    return False, f"rejected_dtype:output_tuple_mismatch:{entry.entry_id}"


def resolve_entry_core_type(
    entry: ProbedAbiEntry, operands: tuple[OperandPortSig, ...] | None = None, outputs: tuple[OperandPortSig, ...] | None = None,
) -> Slot[DeclaredCoreType]:
    """Return the declarative per-tuple core type for ``entry`` and matched I/O ports."""
    core_types = entry.tuple_core_types
    if not core_types:
        return EMPTY_SLOT
    selected: TupleCoreType = ""
    if operands is not None and outputs is not None:
        selected = next((core_types[i] for i, spec in enumerate(entry.dtype_tuple) if _matches_port_row(spec, operands) and _matches_port_row(entry.allowed_output_tuples[i], outputs)), "")
    elif len(set(core_types)) == 1:
        selected = core_types[0]
    return Slot.of(selected) if selected else EMPTY_SLOT


_GDN_PACKED_VIEW_ROLES = frozenset({"query", "key", "value", "beta", "g"})


def _gdn_launch_ports(
    abi_id: str,
    operands: tuple[OperandPortSig, ...],
) -> Slot[DeclaredLaunchPortContract]:
    if not operands or abi_id != cann_symbols.RecurrentGatedDeltaRuleV2:
        return EMPTY_SLOT
    ins = tuple(
        DeclaredLaunchPort(
            port.role or f"in{idx}",
            "",
            "ND",
            f"@{idx}_packed" if port.role in _GDN_PACKED_VIEW_ROLES else f"@{idx}",
        )
        for idx, port in enumerate(operands)
    )
    outs = (
        DeclaredLaunchPort("out", "", "ND", "@0"),
        DeclaredLaunchPort("state", "", "ND", "@ref:state"),
    )
    return Slot.of(DeclaredLaunchPortContract(ins, outs))


def resolve_entry_launch_ports(
    entry: ProbedAbiEntry, operands: tuple[OperandPortSig, ...] = (), outputs: tuple[OperandPortSig, ...] = (),
) -> Slot[DeclaredLaunchPortContract]:
    """Return declarative CANN launch port contract for ``entry`` and matched I/O ports."""
    if entry.tuple_launch_ports and operands and outputs:
        matched = next((entry.tuple_launch_ports[i] for i, s in enumerate(entry.dtype_tuple) if _matches_port_row(s, operands) and _matches_port_row(entry.allowed_output_tuples[i], outputs)), EMPTY_SLOT)
        if matched.present:
            return matched
    if not entry.launch_ports.present:
        gdn_lp = _gdn_launch_ports(entry.abi_id, operands)
        if gdn_lp.present:
            return gdn_lp
    return entry.launch_ports


def _matches_plain_dtype_tuple(
    allowed_tuples: tuple[tuple[str, ...], ...],
    requested: Sequence[str],
) -> bool:
    req_norm = tuple(_norm_dtype(item) for item in requested)
    for spec_tuple in allowed_tuples:
        if len(spec_tuple) != len(req_norm):
            continue
        spec_dtypes = tuple(
            _norm_dtype(tok.split(":")[1] if ":" in tok and len(tok.split(":")) >= 2 else tok)
            for tok in spec_tuple
        )
        if spec_dtypes == req_norm:
            return True
    return False


_ACTIVATION_PORT_ROLES = ("x", "x1", "hidden_states")
_WEIGHT_PORT_ROLES = ("weight1", "w", "x2", "weight")
_HEAD_DIM_PORT_ROLES = ("q", "query", "x")
_KV_HEAD_PORT_ROLES = ("ori_kv", "k_cache", "kv_cache", "key", "k", "kv", "window")
_MOE_GATING_TOPK_IDS = frozenset({"torch_npu.npu_moe_gating_top_k", cann_symbols.MoeGatingTopK})
_MLA_PROLOG_WEIGHT_UK_IDS = frozenset({cann_symbols.MlaPrologV3WeightNz, cann_symbols.MlaPrologV4WeightNz})
_MEGAMOE_DISPATCH_MODE_PASSTHROUGH = 0
_MEGAMOE_DISPATCH_MODE_INT8 = 2
_MEGAMOE_DISPATCH_MODE_MXFP = 4
_MEGAMOE_MAX_EXPERTS_A5 = 2048
_MEGAMOE_MAX_EXPERT_PER_RANK_A5 = 1024
_MEGAMOE_MAX_EXPERTS_A23 = 1024
_MEGAMOE_MAX_EXPERT_PER_RANK_A23 = 128
_MEGAMOE_A5_HIDDEN_DIM_MIN = 512
_MEGAMOE_A5_HIDDEN_DIM_MAX = 8192
_MEGAMOE_A5_HIDDEN_DIM_ALIGN = 256
_MEGAMOE_A5_URMA_PLACEMENTS = frozenset({"urma_cross_supernode", "layered_ub_roce"})
_MEGAMOE_A5_URMA_ALLOWED_ACTIVATIONS = frozenset({"swiglu", "situglu", "gelu"})
_MEGAMOE_A5_PREQUANT_DTYPES = frozenset({"fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
_MEGAMOE_A5_MXFP_WEIGHT_DTYPES = frozenset({"fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
_MEGAMOE_A23_INT_WEIGHT_DTYPES = frozenset({"int8", "int4"})
_MEGAMOE_FLOAT_WEIGHT_DTYPES = frozenset({"bf16", "fp16"})
_MEGAMOE_PORT_IDX_X = 1
_MEGAMOE_PORT_IDX_TOPK_IDS = 2
_MEGAMOE_PORT_IDX_TOPK_WEIGHTS = 3
_MEGAMOE_PORT_IDX_WEIGHT1 = 4
_MEGAMOE_PORT_IDX_WEIGHT2 = 5
_MEGAMOE_MX_SCALE_ALIGN = 64
_MEGAMOE_MX_SCALE_TRAILING = 2
_MEGAMOE_A5_MAX_EP = 1024


def _resolve_port_by_roles(
    operands: tuple[OperandPortSig, ...],
    roles: tuple[str, ...],
    fallback_idx: int,
    *,
    exclude: Slot[OperandPortSig] = EMPTY_SLOT,
) -> Slot[OperandPortSig]:
    """Resolve an operand port by canonical role name, falling back to positional index."""
    for role in roles:
        for port in operands:
            if (not exclude.present or port is not exclude.value) and port.role.strip().lower() == role:
                return Slot.of(port)
    if 0 <= fallback_idx < len(operands) and (not exclude.present or operands[fallback_idx] is not exclude.value):
        return Slot.of(operands[fallback_idx])
    return EMPTY_SLOT


def _extract_mkn(query: AbiQueryKey) -> tuple[int, int, int]:
    """Derive ``(M, K, N)`` purely from typed operand/output shapes (zero heuristics)."""
    m_dim, k_dim, n_dim = 0, 0, 0
    act_port = _resolve_port_by_roles(query.operands, _ACTIVATION_PORT_ROLES, 0)
    wt_port = _resolve_port_by_roles(query.operands, _WEIGHT_PORT_ROLES, 1, exclude=act_port)
    if act_port.present:
        act_shape = act_port.value.shape
        if len(act_shape) >= _RANK_2D:
            if act_port.value.transposed:
                m_dim, k_dim = act_shape[-1], act_shape[-2]
            else:
                m_dim, k_dim = act_shape[-2], act_shape[-1]
        elif len(act_shape) == 1:
            k_dim = act_shape[0]
    if wt_port.present and len(wt_port.value.shape) >= _RANK_2D:
        if query.abi_id == cann_symbols.MegaMoe:
            raw_hidden = wt_port.value.shape[-2] if query.soc_arch == "A5" else wt_port.value.shape[-1]
            act_div = 1 if query.activation_kind == "gelu" else _EVEN_DIVISOR
            n_dim = raw_hidden // act_div if raw_hidden > 0 else 0
        elif wt_port.value.layout.startswith("FRACTAL_NZ") and len(wt_port.value.shape) in {_RANK_4D, _RANK_5D}:
            if wt_port.value.transposed:
                n_dim = wt_port.value.shape[-3] * wt_port.value.shape[-2]
            else:
                n_dim = wt_port.value.shape[-4] * wt_port.value.shape[-1]
        else:
            n_dim = wt_port.value.shape[-2] if wt_port.value.transposed else wt_port.value.shape[-1]
    elif query.outputs and query.outputs[0].shape:
        n_dim = query.outputs[0].shape[-1]
    return m_dim, k_dim, n_dim


_ALLGATHER_MM_IDS = frozenset({cann_symbols.AllGatherMatmulV2, cann_symbols.AllGatherMatmul})
_MMRS_IDS = frozenset({cann_symbols.MatmulReduceScatterV2, cann_symbols.MatmulReduceScatter})
_BATCH_3D_MM_IDS = frozenset({
    "torch_npu.npu_transpose_batchmatmul", cann_symbols.TransposeBatchMatMul, cann_symbols.TransposeQuantBatchMatMul,
})
_STRICT_2D_MATMUL_ROLES = frozenset({"collective_gemm"})
_NO_TRANSA_ROLES = frozenset({"collective_gemm", "moe_grouped_matmul", "catlass_template"})
_RANK_2D = 2
_RANK_3D = 3
_ND_MATMUL_MAX_RANK = 6
_ND_MATMUL_MAX_RANK_A23 = 8
_INT32_MAX = (1 << 31) - 1
_CCU_MAX_COMM_BYTES = 63 * 256 * 1024 * 1024  # 15.75 GiB hardware CCU ceiling on Ascend 950
_BITS_PER_BYTE = 8
_DTYPE_BITS: dict[str, int] = {
    "fp4_e2m1": 4,
    "int4": 4,
    "fp8_e4m3fn": 8,
    "fp8_e5m2": 8,
    "hifloat8": 8,
    "int8": 8,
    "uint8": 8,
    "bool": 8,
    "bf16": 16,
    "fp16": 16,
    "int16": 16,
    "fp32": 32,
    "int32": 32,
    "fp64": 64,
    "int64": 64,
}


def _allow_empty_matmul_mn(entry: ProbedAbiEntry, a_dtype: str, b_dtype: str) -> bool:
    """Ascend 950 allows empty m/n (with k>0) on AGMMV2 and BF16/FP16 MMRSV2; A2/A3 forbid empty."""
    if entry.device_arch != "A5":
        return False
    if entry.abi_id in _ALLGATHER_MM_IDS:
        return True
    if entry.abi_id in _MMRS_IDS:
        return _norm_dtype(a_dtype) in {"bf16", "fp16"} and _norm_dtype(b_dtype) in {"bf16", "fp16"}
    return False


def _decode_perm_3d(
    params: Mapping[str, float],
    key: str,
    default: tuple[int, int, int],
) -> Slot[tuple[int, int, int]]:
    if key not in params:
        return Slot.of(default)
    raw = params[key]
    if raw != int(raw):
        return EMPTY_SLOT
    perm = _PERM_3D_TABLE.get(int(raw))
    return Slot.of(perm) if perm is not None else EMPTY_SLOT


def _check_transpose_batch_matmul_equations(
    entry: ProbedAbiEntry, query: AbiQueryKey,
) -> Slot[str]:
    """Enforce rank-3 perm, arch, bias, batch_split_factor, and output equations for TransposeBatchMatMul."""
    a_port, b_port = query.operands[0], query.operands[1]
    if len(a_port.shape) != _RANK_3D:
        return Slot.of(f"rejected_shape_or_align:x1_rank_invalid:{len(a_port.shape)}D_not_in_[{_RANK_3D}]")
    if len(b_port.shape) != _RANK_3D:
        return Slot.of(f"rejected_shape_or_align:x2_rank_invalid:{len(b_port.shape)}D_not_in_[{_RANK_3D}]")
    params = dict(query.activation_params)
    px1_match = _decode_perm_3d(params, "perm_x1", _TRANSPOSED_PERM_X if a_port.transposed else _DEFAULT_PERM_X)
    px2_match = _decode_perm_3d(params, "perm_x2", _TRANSPOSED_PERM_X if b_port.transposed else _DEFAULT_PERM_X)
    py_match = _decode_perm_3d(params, "perm_y", _DEFAULT_PERM_Y)
    if not (px1_match.present and px2_match.present and py_match.present):
        px1_value, px2_value, py_value = (
            px1_match.value if px1_match.present else None, px2_match.value if px2_match.present else None, py_match.value if py_match.present else None,
        )
        return Slot.of(
            f"rejected_shape_or_align:tbmm_perm_invalid:{entry.abi_id}:px1={px1_value},px2={px2_value},py={py_value}"
        )
    px1, px2, py = px1_match.value, px2_match.value, py_match.value
    if px1 not in _VALID_TBMM_PERM_X1 or px2 not in _VALID_TBMM_PERM_X2 or py not in _VALID_TBMM_PERM_Y:
        return Slot.of(f"rejected_shape_or_align:tbmm_perm_invalid:{entry.abi_id}:px1={px1},px2={px2},py={py}")
    raw_split = params.get("batch_split_factor", 1.0)
    if raw_split < 1 or raw_split != int(raw_split):
        return Slot.of(f"rejected_shape_or_align:tbmm_split_invalid:{raw_split}")
    split = int(raw_split)
    is_batch_first_y = py == _DEFAULT_PERM_X
    if is_batch_first_y and (entry.device_arch != "A5" or split > 1):
        return Slot.of(f"rejected_shape_or_align:tbmm_bmn_requires_a5_no_split:{entry.device_arch}:split={split}")
    if (px1 == _TRANSPOSED_PERM_X or px2 in _TBMM_BATCH_CENTERED_X2) and (entry.device_arch != "A5" or not is_batch_first_y):
        return Slot.of(f"rejected_shape_or_align:tbmm_transa_or_bcentered_requires_a5_bmn:{entry.device_arch}")
    if entry.device_arch != "A5" and px2 == _TRANSPOSED_PERM_X and (px1 != _DEFAULT_PERM_Y or split > 1):
        return Slot.of(f"rejected_shape_or_align:tbmm_transb_requires_mbk_no_split:{entry.device_arch}:split={split}")
    if query.has_bias and (entry.device_arch != "A5" or split > 1):
        return Slot.of(f"rejected_dtype:tbmm_bias_requires_a5_no_split:{entry.device_arch}:split={split}")
    a_b, a_m, a_k = a_port.shape[px1[0]], a_port.shape[px1[1]], a_port.shape[px1[2]]
    b_b, b_k, b_n = b_port.shape[px2[0]], b_port.shape[px2[1]], b_port.shape[px2[2]]
    if a_b <= 0 or a_m <= 0 or a_k <= 0 or b_n <= 0:
        return Slot.of(f"rejected_shape_or_align:empty_tensor_unsupported:{entry.abi_id}:b={a_b},m={a_m},k={a_k},n={b_n}")
    if a_b != b_b:
        return Slot.of(f"rejected_shape_or_align:tbmm_batch_mismatch:a_b={a_b}!=b_b={b_b}")
    if a_k != b_k:
        return Slot.of(f"rejected_shape_or_align:matmul_k_mismatch:a_k={a_k}!=b_k={b_k}")
    if entry.abi_id == cann_symbols.TransposeQuantBatchMatMul:
        # ops-nn CheckPermValid / CheckScalex{1,2}Valid. MX scales pair
        # consecutive 32-element K groups. Their B axis follows each input.
        if px1 != _DEFAULT_PERM_Y or px2 not in {_DEFAULT_PERM_X, _TRANSPOSED_PERM_X} or py != _DEFAULT_PERM_Y:
            return Slot.of(f"rejected_shape_or_align:tqbmm_perm_invalid:{px1},{px2},{py}")
        groups, remainder = divmod(a_k, _MX_BLOCK_SIZE * _MX_SCALE_ALIGN)
        if remainder or split != 1 or query.has_bias:
            return Slot.of(f"rejected_shape_or_align:tqbmm_mx_invalid:k={a_k},split={split},bias={query.has_bias}")
        x2_scale = (b_b, groups, b_n, _MX_SCALE_ALIGN) if px2 == _DEFAULT_PERM_X else (b_b, b_n, groups, _MX_SCALE_ALIGN)
        scales = tuple(p.shape for p in query.operands[2:])
        if scales != ((a_m, a_b, groups, _MX_SCALE_ALIGN), x2_scale):
            return Slot.of(f"rejected_shape_or_align:tqbmm_mx_scale_mismatch:{scales}")
    if split > 1 and a_b % split != 0:
        return Slot.of(f"rejected_shape_or_align:tbmm_split_indivisible:b={a_b}%split={split}")
    if not query.outputs:
        return EMPTY_SLOT
    out_shape = query.outputs[0].shape
    if len(out_shape) != _RANK_3D:
        return Slot.of(f"rejected_shape_or_align:out_rank_invalid:{len(out_shape)}D_not_in_[{_RANK_3D}]")
    if split > 1:
        expected_out = (split, a_m, (a_b * b_n) // split)
    else:
        logical_out = (a_b, a_m, b_n)
        expected_out = (logical_out[py[0]], logical_out[py[1]], logical_out[py[2]])
    if out_shape != expected_out:
        return Slot.of(f"rejected_shape_or_align:tbmm_out_shape_mismatch:{out_shape}!={expected_out}")
    return EMPTY_SLOT


def _allowed_fractal_nz_c0(layout: str, dtype: str) -> tuple[int, ...]:
    if layout == "FRACTAL_NZ_C0_16":
        return (_FRACTAL_NZ_C0_2B,)
    if layout == "FRACTAL_NZ_C0_32":
        return (_FRACTAL_NZ_C0_1B,)
    canon = _DTYPE_ALIASES.get(dtype.lower(), dtype.lower())
    return _FRACTAL_NZ_C0_BY_DTYPE.get(canon, ())


def _check_matmul_shape_equations(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce rank, transpose, empty-tensor, INT32 bounds, K, and output (M, N) matmul equations."""
    if entry.role not in _MATMUL_ROLES or len(query.operands) < _RANK_2D:
        return EMPTY_SLOT
    if entry.abi_id in _BATCH_3D_MM_IDS:
        return _check_transpose_batch_matmul_equations(entry, query)
    a_port, b_port = query.operands[0], query.operands[1]
    if entry.role in _NO_TRANSA_ROLES and a_port.transposed:
        return Slot.of(f"rejected_shape_or_align:transposed_x1_unsupported:{entry.abi_id}")

    strict_a_roles = _STRICT_2D_MATMUL_ROLES | {"moe_grouped_matmul", "catlass_template"}
    allowed_a_ranks = {_RANK_2D} if entry.role in strict_a_roles else {_RANK_2D, _RANK_3D}
    folds_nd_batch = (
        entry.abi_id == cann_symbols.Matmul
        and a_port.layout == b_port.layout == "ND"
        and len(b_port.shape) == _RANK_2D
    )
    if folds_nd_batch and not a_port.transposed:
        max_rank = _ND_MATMUL_MAX_RANK_A23 if entry.device_arch in {"A2", "A3"} else _ND_MATMUL_MAX_RANK
        allowed_a_ranks = set(range(_RANK_2D, max_rank + 1))
    is_nz_b = b_port.layout.startswith("FRACTAL_NZ")
    if entry.role in _STRICT_2D_MATMUL_ROLES:
        allowed_b_ranks = {_RANK_2D, _RANK_4D} if is_nz_b else {_RANK_2D}
    else:
        allowed_b_ranks = {_RANK_2D, _RANK_3D, _RANK_4D, _RANK_5D} if is_nz_b else {_RANK_2D, _RANK_3D}
    # Reject 0-D scalars (shape == ()) and any unsupported operand rank unconditionally.
    if len(a_port.shape) not in allowed_a_ranks:
        return Slot.of(f"rejected_shape_or_align:x1_rank_invalid:{len(a_port.shape)}D_not_in_{sorted(allowed_a_ranks)}")
    if len(b_port.shape) not in allowed_b_ranks:
        return Slot.of(f"rejected_shape_or_align:x2_rank_invalid:{len(b_port.shape)}D_not_in_{sorted(allowed_b_ranks)}")

    a_m = a_port.shape[-1] if a_port.transposed else a_port.shape[-2]
    a_k = a_port.shape[-2] if a_port.transposed else a_port.shape[-1]
    is_physical_nz_b = is_nz_b and len(b_port.shape) in {_RANK_4D, _RANK_5D}
    expected_nz_batch: Slot[int] = EMPTY_SLOT
    if is_physical_nz_b:
        if b_port.transposed:
            k1, n1, n0, k0 = b_port.shape[-4], b_port.shape[-3], b_port.shape[-2], b_port.shape[-1]
        else:
            n1, k1, k0, n0 = b_port.shape[-4], b_port.shape[-3], b_port.shape[-2], b_port.shape[-1]
        allowed_c0 = _allowed_fractal_nz_c0(b_port.layout, b_port.dtype)
        if b_port.shape[-2] != _FRACTAL_NZ_CUBE_ROWS or (allowed_c0 and b_port.shape[-1] not in allowed_c0):
            return (
                Slot.of(f"rejected_shape_or_align:matmul_nz_tile_invalid:"
                f"shape={b_port.shape},dtype={b_port.dtype},layout={b_port.layout}")
            )
        b_k = k1 * k0
        b_n = n1 * n0
        if a_k <= 0 or k0 <= 0 or n0 <= 0 or k1 <= 0 or n1 <= 0 or ((a_k + k0 - 1) // k0) != k1:
            return Slot.of(f"rejected_shape_or_align:matmul_k_mismatch:a_k={a_k}!=b_nz_k={b_k}")
        if len(b_port.shape) == _RANK_5D and entry.role != "moe_grouped_matmul":
            b_batch = b_port.shape[0]
            if b_batch <= 0:
                return Slot.of(f"rejected_shape_or_align:matmul_nz_batch_invalid:b_batch={b_batch}")
            if len(a_port.shape) == _RANK_3D:
                a_batch = a_port.shape[0]
                if a_batch <= 0 or (a_batch != b_batch and a_batch != 1 and b_batch != 1):
                    return Slot.of(f"rejected_shape_or_align:matmul_batch_mismatch:a_batch={a_batch}!=b_batch={b_batch}")
                expected_nz_batch = Slot.of(max(a_batch, b_batch))
            else:
                expected_nz_batch = Slot.of(b_batch)
    else:
        b_k = b_port.shape[-1] if b_port.transposed else b_port.shape[-2]
        b_n = b_port.shape[-2] if b_port.transposed else b_port.shape[-1]
        if a_k <= 0 or b_k <= 0 or a_k != b_k:
            return Slot.of(f"rejected_shape_or_align:matmul_k_mismatch:a_k={a_k}!=b_k={b_k}")

    # aclnn_grouped_matmul.cpp CheckZeroShape returns an empty executor
    # for an all-empty X list. A rank with no dispatched rows still joins EP.
    empty_group = (
        entry.role == "moe_grouped_matmul" and entry.abi_id == cann_symbols.GroupedMatmul
        and a_m == 0 and b_n > 0
    )
    allow_empty_mn = empty_group or _allow_empty_matmul_mn(entry, a_port.dtype, b_port.dtype)
    if not allow_empty_mn and (a_m <= 0 or b_n <= 0):
        return Slot.of(f"rejected_shape_or_align:empty_tensor_unsupported:{entry.abi_id}:m={a_m},n={b_n}")
    if entry.abi_id in (_ALLGATHER_MM_IDS | _MMRS_IDS) and (a_m > _INT32_MAX or b_n > _INT32_MAX):
        return Slot.of(f"rejected_shape_or_align:dim_exceeds_int32_max:m={a_m},n={b_n}")

    if not query.outputs:
        return EMPTY_SLOT
    out_shape = query.outputs[0].shape
    allowed_out_ranks = {_RANK_2D, len(a_port.shape)} if folds_nd_batch else allowed_a_ranks
    if len(out_shape) not in allowed_out_ranks:
        return Slot.of(f"rejected_shape_or_align:out_rank_invalid:{len(out_shape)}D_not_in_{sorted(allowed_out_ranks)}")
    if expected_nz_batch.present and (len(out_shape) != _RANK_3D or out_shape[0] != expected_nz_batch.value):
        return (
            Slot.of(f"rejected_shape_or_align:matmul_nz_out_batch_mismatch:"
            f"out={out_shape},expected_batch={expected_nz_batch.value}")
        )
    out_m, out_n = out_shape[-2], out_shape[-1]
    n_matches = (
        (out_n > 0 and ((out_n + n0 - 1) // n0) == n1) if is_physical_nz_b
        else (out_n == b_n)
    )
    if not n_matches or (not allow_empty_mn and out_n <= 0):
        return Slot.of(f"rejected_shape_or_align:matmul_n_mismatch:out_n={out_n}!=b_n={b_n}")
    ws = max(1, int(query.world_size))
    if entry.abi_id in _ALLGATHER_MM_IDS:
        expected_m = a_m * ws
        if out_m != expected_m or out_m > _INT32_MAX:
            return Slot.of(f"rejected_shape_or_align:agmm_out_m_mismatch:out_m={out_m}!=x1_m*ws={expected_m}")
        if len(query.outputs) >= _RANK_2D:
            g_shape = query.outputs[1].shape
            if len(g_shape) != _RANK_2D or g_shape != (expected_m, a_k):
                return Slot.of(f"rejected_shape_or_align:agmm_gather_out_mismatch:{g_shape}!={(expected_m, a_k)}")
    elif entry.abi_id in _MMRS_IDS:
        if a_m % ws != 0:
            return Slot.of(f"rejected_shape_or_align:mmrs_m_not_divisible:m={a_m}%ws={ws}")
        expected_m = a_m // ws
        if out_m != expected_m:
            return Slot.of(f"rejected_shape_or_align:mmrs_out_m_mismatch:out_m={out_m}!=x1_m/ws={expected_m}")
    elif folds_nd_batch and len(a_port.shape) > _RANK_2D:
        # CANN folds the activation batch into M, then reshapes to the requested view.
        batch_shape = a_port.shape[:-2]
        batch = math.prod(batch_shape)
        valid_outs = {(batch * a_m, out_n), (*batch_shape, a_m, out_n)}
        if batch <= 0 or out_shape not in valid_outs:
            return Slot.of(f"rejected_shape_or_align:matmul_out_shape_mismatch:{out_shape}_not_in_{sorted(valid_outs)}")
    elif out_m != a_m:
        return Slot.of(f"rejected_shape_or_align:matmul_m_mismatch:out_m={out_m}!=a_m={a_m}")
    return EMPTY_SLOT


def _check_weight_only_int4_antiquant(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Check weight-only antiquant (per-group INT4 or per-channel INT8) against CANN CheckParams."""
    if len(query.operands) not in {_RANK_3D, _RANK_4D}:
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_requires_scale")
    x, weight, scale, *offset = query.operands
    if offset and (offset[0].shape != scale.shape or offset[0].dtype != scale.dtype):
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_offset_shape")
    if x.transposed or len(weight.shape) != _RANK_2D:
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_geometry")
    k, n = reversed(weight.shape) if weight.transposed else weight.shape
    if weight.dtype == "int8" and not weight.group_shape:
        if scale.shape not in {(n,), (1, n)}:
            return Slot.of("rejected_shape_or_align:weight_only_antiquant_scale_shape")
        return EMPTY_SLOT
    if len(weight.group_shape) != 1:
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_geometry")
    (group,) = weight.group_shape
    if not 0 < group < k or group % _ANTIQUANT_GROUP_ALIGNMENT:
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_group_size")
    if (k if weight.transposed else n) % _EVEN_DIVISOR:
        return Slot.of("rejected_shape_or_align:weight_only_int4_packed_axis")
    if scale.shape != ((k + group - 1) // group, n):
        return Slot.of("rejected_shape_or_align:weight_only_antiquant_scale_shape")
    return EMPTY_SLOT


def _check_collective_shape_equations(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce the input/output shape equations for standalone HCCL collectives."""
    if entry.role != "collective" or not query.operands or not query.outputs:
        return EMPTY_SLOT
    in_shape = query.operands[0].shape
    out_shape = query.outputs[0].shape
    if not in_shape or not out_shape:
        return Slot.of(f"rejected_shape_or_align:collective_scalar_unsupported:{entry.abi_id}")
    ws = max(1, int(query.world_size))
    if entry.abi_id == "hcom_allGather":
        valid_outs = {
            (in_shape[0] * ws, *in_shape[1:]),
            (ws, *in_shape),
            (*in_shape[:-1], in_shape[-1] * ws),
        }
        if out_shape not in valid_outs:
            return Slot.of(f"rejected_shape_or_align:allgather_out_shape_mismatch:{out_shape}_not_in_{sorted(valid_outs)}")
    elif entry.abi_id == "hcom_reduceScatter":
        valid_ins = {
            (out_shape[0] * ws, *out_shape[1:]),
            (ws, *out_shape),
            (*out_shape[:-1], out_shape[-1] * ws),
        }
        if in_shape not in valid_ins:
            return Slot.of(f"rejected_shape_or_align:reducescatter_shape_mismatch:{in_shape}_vs_{out_shape}_ws={ws}")
    elif entry.abi_id in {"hcom_allReduce", "HcclBroadcast", "hcom_send_", "hcom_receive_"}:
        if out_shape != in_shape:
            return Slot.of(f"rejected_shape_or_align:collective_shape_mismatch:{out_shape}!={in_shape}")
    elif entry.abi_id == "hcom_alltoall":
        if len(out_shape) != len(in_shape) or out_shape[1:] != in_shape[1:]:
            return Slot.of(f"rejected_shape_or_align:alltoall_trailing_shape_mismatch:{out_shape}_vs_{in_shape}")
    elif entry.abi_id == "hcom_alltoallv" and (
        len(out_shape) != len(in_shape) or out_shape[1:] != in_shape[1:]
    ):
        return Slot.of(f"rejected_shape_or_align:alltoallv_trailing_shape_mismatch:{out_shape}_vs_{in_shape}")
    return EMPTY_SLOT


def _check_comm_bytes_cap(entry: ProbedAbiEntry, query: AbiQueryKey, m_dim: int, k_dim: int, n_dim: int) -> Slot[str]:
    """Enforce CANN CCU communication volume ceilings declared in ``max_comm_bytes_formula``."""
    formula = entry.shape_constraints.max_comm_bytes_formula
    if not formula or formula == "none" or query.rank_placement != "ub_ccu_intramachine":
        return EMPTY_SLOT
    cap_bits = _CCU_MAX_COMM_BYTES * _BITS_PER_BYTE
    if formula == "ag_63x256MiB" and query.operands:
        x1_bits = _DTYPE_BITS.get(_norm_dtype(query.operands[0].dtype), 16)
        comm_bits = m_dim * k_dim * x1_bits * max(1, int(query.world_size))
        if comm_bits > cap_bits:
            return (
                Slot.of(f"rejected_shape_or_align:agmm_ccu_comm_bytes_exceeded:"
                f"{comm_bits // _BITS_PER_BYTE}>{_CCU_MAX_COMM_BYTES}")
            )
    elif formula == "mmrs_ccu_out_cap" and query.outputs:
        out_bits = _DTYPE_BITS.get(_norm_dtype(query.outputs[0].dtype), 16)
        comm_bits = m_dim * n_dim * out_bits
        if comm_bits > cap_bits:
            return (
                Slot.of(f"rejected_shape_or_align:mmrs_ccu_comm_bytes_exceeded:"
                f"{comm_bits // _BITS_PER_BYTE}>{_CCU_MAX_COMM_BYTES}")
            )
    return EMPTY_SLOT


def _check_megamoe_mode_and_params(
    entry: ProbedAbiEntry, query: AbiQueryKey, x_p: OperandPortSig, w1_p: OperandPortSig,
) -> Slot[str]:
    """Validate CANN ``aclnnMegaMoe`` dispatch mode, active mask, bias, placement, and activation params."""
    x_dt = _norm_dtype(x_p.dtype)
    w1_dt = _norm_dtype(w1_p.dtype)
    if entry.device_arch == "A5":
        if query.has_active_mask:
            return Slot.of("rejected_shape_or_align:megamoe_a5_forbids_active_mask")
        if query.world_size > _MEGAMOE_A5_MAX_EP:
            return Slot.of(f"rejected_rank_domain:megamoe_a5_ep_exceeds_max:ep={query.world_size}")
        if x_dt in _MEGAMOE_A5_PREQUANT_DTYPES:
            if query.dispatch_quant_mode != _MEGAMOE_DISPATCH_MODE_PASSTHROUGH:
                return Slot.of(f"rejected_shape_or_align:megamoe_a5_prequant_requires_mode_0:got={query.dispatch_quant_mode}")
            if query.rank_placement != "ub_ccu_intramachine":
                return Slot.of(f"rejected_rank_domain:megamoe_a5_prequant_requires_mte:placement={query.rank_placement}")
        elif x_dt == "bf16" and w1_dt in _MEGAMOE_A5_MXFP_WEIGHT_DTYPES:
            if query.dispatch_quant_mode != _MEGAMOE_DISPATCH_MODE_MXFP:
                return Slot.of(f"rejected_shape_or_align:megamoe_a5_mxfp_requires_mode_4:got={query.dispatch_quant_mode}")
        elif x_dt == "bf16" and w1_dt == "bf16":
            if query.dispatch_quant_mode != _MEGAMOE_DISPATCH_MODE_PASSTHROUGH:
                return Slot.of(f"rejected_shape_or_align:megamoe_a5_bf16_requires_mode_0:got={query.dispatch_quant_mode}")
        else:
            return Slot.of(f"rejected_dtype:megamoe_a5_unsupported_xw_pair:x={x_dt},w1={w1_dt}")
        if (query.rank_placement in _MEGAMOE_A5_URMA_PLACEMENTS
                and query.activation_kind not in _MEGAMOE_A5_URMA_ALLOWED_ACTIVATIONS):
            return Slot.of(f"rejected_dtype:megamoe_a5_urma_forbids_activation:{query.activation_kind}")
        params = dict(query.activation_params)
        if query.activation_kind == "situglu":
            beta = params.get("beta")
            if beta is None or not math.isfinite(beta) or beta <= 0.0:
                return Slot.of(f"rejected_shape_or_align:megamoe_a5_situglu_beta_invalid:{beta}")
            if "linear_beta" in params:
                lb = params["linear_beta"]
                if not math.isfinite(lb) or lb <= 0.0:
                    return Slot.of(f"rejected_shape_or_align:megamoe_a5_situglu_linear_beta_invalid:{lb}")
        elif query.activation_kind in {"swiglu", "swiglustep"} and "clamp" in params:
            cl = params["clamp"]
            if not math.isfinite(cl) or cl < 0.0:
                return Slot.of(f"rejected_shape_or_align:megamoe_a5_swiglu_clamp_invalid:{cl}")
        return EMPTY_SLOT

    expected_dqm = (
        _MEGAMOE_DISPATCH_MODE_INT8 if w1_dt in _MEGAMOE_A23_INT_WEIGHT_DTYPES
        else (_MEGAMOE_DISPATCH_MODE_PASSTHROUGH if w1_dt in _MEGAMOE_FLOAT_WEIGHT_DTYPES else -1)
    )
    if expected_dqm < 0 or query.dispatch_quant_mode != expected_dqm:
        return (
            Slot.of(f"rejected_shape_or_align:megamoe_a23_dispatch_quant_mode_mismatch:"
            f"got={query.dispatch_quant_mode},expected={expected_dqm}")
        )
    if w1_dt == "int4" and not query.has_bias:
        return Slot.of("rejected_dtype:megamoe_a23_int4_requires_bias")
    if w1_dt != "int4" and query.has_bias:
        return Slot.of(f"rejected_dtype:megamoe_a23_bias_forbidden_for_{w1_dt}")
    return EMPTY_SLOT


def _check_megamoe_a5_scales(
    query: AbiQueryKey,
    x_p: OperandPortSig,
    w1_p: OperandPortSig,
    w2_p: OperandPortSig,
    per_rank: int,
    h_dim: int,
    w1_hidden: int,
    w2_inter: int,
) -> Slot[str]:
    """Validate A5 pre-quantized ``x`` E8M0 scale shape and MX weight scale trailing-2 geometry."""
    x_dt = _norm_dtype(x_p.dtype)
    if x_dt in _MEGAMOE_A5_PREQUANT_DTYPES:
        exp_x_scale = (x_p.shape[0], (h_dim + _MX_BLOCK_SIZE - 1) // _MX_BLOCK_SIZE)
        scales_p = _resolve_port_by_roles(query.operands, ("scales",), -1)
        actual_x_scale = scales_p.value.shape if scales_p.present else x_p.scale_shape
        if actual_x_scale != exp_x_scale:
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_x_scale_shape_mismatch:{actual_x_scale}!={exp_x_scale}")
    if _norm_dtype(w1_p.dtype) in _MEGAMOE_A5_MXFP_WEIGHT_DTYPES:
        prefix: tuple[int, ...] = (per_rank,) if len(w1_p.shape) == _RANK_3D else ()
        exp_w1_s = (
            *prefix, w1_hidden,
            (h_dim + _MEGAMOE_MX_SCALE_ALIGN - 1) // _MEGAMOE_MX_SCALE_ALIGN,
            _MEGAMOE_MX_SCALE_TRAILING,
        )
        exp_w2_s = (
            *prefix, h_dim,
            (w2_inter + _MEGAMOE_MX_SCALE_ALIGN - 1) // _MEGAMOE_MX_SCALE_ALIGN,
            _MEGAMOE_MX_SCALE_TRAILING,
        )
        if w1_p.scale_shape != exp_w1_s:
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_w1_scale_shape_mismatch:{w1_p.scale_shape}!={exp_w1_s}")
        if w2_p.scale_shape != exp_w2_s:
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_w2_scale_shape_mismatch:{w2_p.scale_shape}!={exp_w2_s}")
    return EMPTY_SLOT


def _check_megamoe_constraints(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce CANN 9.3 ``aclnnMegaMoe`` coupled dispatch/mask/placement/expert/weight invariants."""
    ws = max(1, int(query.world_size))
    is_a5 = entry.device_arch == "A5"
    max_e = _MEGAMOE_MAX_EXPERTS_A5 if is_a5 else _MEGAMOE_MAX_EXPERTS_A23
    max_per_rank = _MEGAMOE_MAX_EXPERT_PER_RANK_A5 if is_a5 else _MEGAMOE_MAX_EXPERT_PER_RANK_A23
    if query.moe_expert_num <= 0:
        return Slot.of("rejected_shape_or_align:megamoe_expert_num_missing")
    if query.moe_expert_num < ws or query.moe_expert_num > max_e or (query.moe_expert_num % ws) != 0:
        return Slot.of(f"rejected_shape_or_align:megamoe_experts_indivisible:E={query.moe_expert_num},ep={ws}")
    per_rank = query.moe_expert_num // ws
    if per_rank < 1 or per_rank > max_per_rank:
        return Slot.of(f"rejected_shape_or_align:megamoe_experts_per_rank_out_of_range:per_rank={per_rank},max={max_per_rank}")

    x_p_match = _resolve_port_by_roles(query.operands, ("x",), _MEGAMOE_PORT_IDX_X)
    tk_ids_p = _resolve_port_by_roles(query.operands, ("topk_ids",), _MEGAMOE_PORT_IDX_TOPK_IDS)
    tk_wt_p = _resolve_port_by_roles(query.operands, ("topk_weights",), _MEGAMOE_PORT_IDX_TOPK_WEIGHTS)
    w1_p_match = _resolve_port_by_roles(query.operands, ("weight1",), _MEGAMOE_PORT_IDX_WEIGHT1)
    w2_p_match = _resolve_port_by_roles(query.operands, ("weight2",), _MEGAMOE_PORT_IDX_WEIGHT2)
    if not x_p_match.present or not w1_p_match.present or not w2_p_match.present:
        return Slot.of("rejected_shape_or_align:megamoe_required_ports_missing")
    x_p, w1_p, w2_p = x_p_match.value, w1_p_match.value, w2_p_match.value
    mode_err = _check_megamoe_mode_and_params(entry, query, x_p, w1_p)
    if mode_err.present:
        return mode_err

    if len(x_p.shape) != _RANK_2D or x_p.shape[0] <= 0 or x_p.shape[1] <= 0:
        return Slot.of(f"rejected_shape_or_align:megamoe_x_must_be_2d:got={x_p.shape}")
    h_dim = x_p.shape[1]
    act_div = 1 if query.activation_kind == "gelu" else _EVEN_DIVISOR
    if is_a5:
        if len(w1_p.shape) not in {_RANK_2D, _RANK_3D} or len(w1_p.shape) != len(w2_p.shape):
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_weight_rank_invalid:w1={w1_p.shape},w2={w2_p.shape}")
        if len(w1_p.shape) == _RANK_3D and (w1_p.shape[0] != per_rank or w2_p.shape[0] != per_rank):
            return (
                Slot.of(f"rejected_shape_or_align:megamoe_weight_local_experts_mismatch:"
                f"w1={w1_p.shape[0]},w2={w2_p.shape[0]},expected={per_rank}")
            )
        w1_hidden, w1_h = w1_p.shape[-2], w1_p.shape[-1]
        w2_h, w2_inter = w2_p.shape[-2], w2_p.shape[-1]
        if w1_h != h_dim or w2_h != h_dim:
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_hidden_mismatch:x_h={h_dim},w1={w1_p.shape},w2={w2_p.shape}")
        if (w1_hidden < _MEGAMOE_A5_HIDDEN_DIM_MIN
                or w1_hidden > _MEGAMOE_A5_HIDDEN_DIM_MAX
                or (w1_hidden % _MEGAMOE_A5_HIDDEN_DIM_ALIGN) != 0):
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_hidden_dim_invalid:hidden_dim={w1_hidden}")
        if (w1_hidden % act_div) != 0 or w2_inter != w1_hidden // act_div:
            return Slot.of(f"rejected_shape_or_align:megamoe_a5_inter_mismatch:w1={w1_p.shape},w2={w2_p.shape},act={query.activation_kind}")
        scale_err = _check_megamoe_a5_scales(query, x_p, w1_p, w2_p, per_rank, h_dim, w1_hidden, w2_inter)
        if scale_err.present:
            return scale_err
    else:
        if len(w1_p.shape) != _RANK_2D or len(w2_p.shape) != _RANK_2D:
            return Slot.of(f"rejected_shape_or_align:megamoe_a23_weights_must_be_2d:w1={w1_p.shape},w2={w2_p.shape}")
        w1_h, w1_hidden = w1_p.shape[0], w1_p.shape[1]
        w2_inter, w2_h = w2_p.shape[0], w2_p.shape[1]
        if w1_h != h_dim or w2_h != h_dim:
            return Slot.of(f"rejected_shape_or_align:megamoe_a23_hidden_mismatch:x_h={h_dim},w1={w1_p.shape},w2={w2_p.shape}")
        if (w1_hidden % act_div) != 0 or w2_inter != w1_hidden // act_div:
            return Slot.of(f"rejected_shape_or_align:megamoe_a23_inter_mismatch:w1={w1_p.shape},w2={w2_p.shape},act={query.activation_kind}")
    if query.top_k > 0 and tk_ids_p.present and tk_ids_p.value.shape != (x_p.shape[0], query.top_k):
        return Slot.of(f"rejected_shape_or_align:megamoe_topk_ids_shape_mismatch:{tk_ids_p.value.shape}!={(x_p.shape[0], query.top_k)}")
    if tk_ids_p.present and tk_wt_p.present and tk_wt_p.value.shape != tk_ids_p.value.shape:
        return Slot.of(f"rejected_shape_or_align:megamoe_topk_weights_shape_mismatch:{tk_wt_p.value.shape}!={tk_ids_p.value.shape}")
    if query.outputs:
        if query.outputs[0].shape != x_p.shape:
            return Slot.of(f"rejected_shape_or_align:megamoe_y_shape_mismatch:{query.outputs[0].shape}!={x_p.shape}")
        if len(query.outputs) >= _RANK_2D and query.outputs[1].shape != (per_rank,):
            return Slot.of(f"rejected_shape_or_align:megamoe_expert_token_nums_shape_mismatch:{query.outputs[1].shape}!={(per_rank,)}")
    return EMPTY_SLOT


_MX_QUANT_EPILOGUE_IDS = frozenset({"QuantFourOverSixA5", "catlass_epilogue_dual_level_quant_mx"})
_ATTN_FUSION_SHAPE_IDS = frozenset({cann_symbols.KvCompressEpilog, "InplacePartialRotaryMul", "RmsNormRopeConcatFused"})


def _check_dispatch_v2_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce ``aclnnMoeDistributeDispatchV2`` worst-case receive capacity conservation."""
    if not query.operands or not query.outputs:
        return EMPTY_SLOT
    x_s = query.operands[0].shape
    out_s = query.outputs[0].shape
    if len(x_s) != _RANK_2D or len(out_s) != _RANK_2D or x_s[0] <= 0 or x_s[1] <= 0:
        return Slot.of(f"rejected_shape_or_align:dispatch_v2_rank_invalid:x={x_s},expand_x={out_s}")
    if out_s[1] != x_s[1]:
        return Slot.of(f"rejected_shape_or_align:dispatch_v2_hidden_mismatch:x={x_s},expand_x={out_s}")
    ws = max(1, int(query.world_size))
    if ws > 1 and query.moe_expert_num > 0 and query.top_k > 0:
        local_experts = (query.moe_expert_num + ws - 1) // ws
        min_capacity = x_s[0] * ws * min(local_experts, query.top_k)
        if out_s[0] < min_capacity:
            return Slot.of(f"rejected_shape_or_align:dispatch_v2_expand_x_capacity_underflow:{out_s[0]}<{min_capacity}")
    return EMPTY_SLOT


def _check_moe_gating_topk_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce MoE gating TopK expert-count and router bias shape invariants."""
    x_shape = query.operands[0].shape
    if len(x_shape) != _RANK_2D:
        return Slot.of(f"rejected_shape_or_align:moe_gating_x_must_be_2d:got={len(x_shape)}D")
    if x_shape[1] <= 0:
        return Slot.of(f"rejected_shape_or_align:moe_gating_experts_nonpositive:got={x_shape[1]}")
    if query.moe_expert_num > 0 and query.moe_expert_num != x_shape[1]:
        return (
            Slot.of(f"rejected_shape_or_align:moe_gating_expert_num_mismatch:"
            f"moe_expert_num={query.moe_expert_num}!=x_cols={x_shape[1]}")
        )
    if query.top_k > x_shape[1]:
        return Slot.of(f"rejected_shape_or_align:moe_gating_topk_exceeds_experts:k={query.top_k}>E={x_shape[1]}")
    if query.outputs and query.outputs[0].shape and query.outputs[0].shape[-1] > x_shape[1]:
        return Slot.of(f"rejected_shape_or_align:moe_gating_out_k_exceeds_experts:out_k={query.outputs[0].shape[-1]}>E={x_shape[1]}")
    if len(query.operands) >= _RANK_2D:
        b_shape = query.operands[1].shape
        if len(b_shape) != 1 or b_shape[0] != x_shape[1]:
            return Slot.of(f"rejected_shape_or_align:moe_gating_bias_invalid:{b_shape}_vs_E={x_shape[1]}")
    return EMPTY_SLOT


def _check_moe_token_permute_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce ``aclnnMoeTokenPermute`` token/index/output shape conservation."""
    tok_s, idx_s = query.operands[0].shape, query.operands[1].shape
    out_tok_s, sorted_idx_s = query.outputs[0].shape, query.outputs[1].shape
    if (len(tok_s) < _RANK_2D or any(dim < 0 for dim in tok_s)
            or len(idx_s) not in {1, _RANK_2D} or idx_s[0] != tok_s[0]):
        return Slot.of(f"rejected_shape_or_align:moe_token_permute_in_invalid:tokens={tok_s},indices={idx_s}")
    total = tok_s[0] * (idx_s[1] if len(idx_s) == _RANK_2D else 1)
    if len(sorted_idx_s) != 1 or sorted_idx_s[0] != total:
        return Slot.of(f"rejected_shape_or_align:moe_token_permute_sorted_idx_mismatch:{sorted_idx_s}!=({total},)")
    params = dict(query.activation_params)
    if "num_out_tokens" in params:
        raw_out = int(params["num_out_tokens"])
        expected_out = max(0, min(raw_out + total if raw_out <= 0 else raw_out, total))
    else:
        expected_out = total
    if (len(out_tok_s) < _RANK_2D or any(dim < 0 for dim in out_tok_s)
            or math.prod(out_tok_s[1:]) != math.prod(tok_s[1:])
            or out_tok_s[0] != expected_out):
        return Slot.of(f"rejected_shape_or_align:moe_token_permute_out_mismatch:{out_tok_s}_vs_expected={expected_out}")
    return EMPTY_SLOT


_FLA_GDN_DIM = 128
_FLA_GDN_MAX_GROUP = 16
_SHAREDKV_METADATA_WORDS = 1024
_SHAREDKV_PAGE_MAX = 1024
_SHAREDKV_PAGE_ALIGN = 16


def _check_fla_gdn_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """FLA 7b0b1b7 recurrent_gated_delta_rule_tiling.cpp, required and optional slots."""
    shapes = {p.role: p.shape for p in query.operands}
    q, v, state = shapes["query"], shapes["value"], shapes["state"]
    lengths, slots = shapes["actual_seq_lengths"], shapes["ssm_state_indices"]
    if len(q) != _RANK_3D or len(v) != _RANK_3D or len(state) != _RANK_4D or len(lengths) != 1:
        return Slot.of("rejected_shape_or_align:fla_gdn_rank")
    tokens, hk, width = q
    hv, batch = v[1], lengths[0] - 1
    if min(tokens, hk, hv, batch, state[0]) <= 0 or width != _FLA_GDN_DIM or hv % hk or hv > hk * _FLA_GDN_MAX_GROUP:
        return Slot.of("rejected_shape_or_align:fla_gdn_geometry")
    if shapes["key"] != q or v != (tokens, hv, width) or state[1:] != (hv, width, width) or query.outputs[0].shape != v:
        return Slot.of("rejected_shape_or_align:fla_gdn_qkv_or_state")
    if slots != (tokens,) and not (len(slots) == _RANK_2D and slots[0] == batch and slots[1] > 0):
        return Slot.of("rejected_shape_or_align:fla_gdn_state_slots")
    expected = {"g": (tokens, hv), "beta": (tokens, hv), "num_accepted_tokens": (batch,), "A_log": (hv,), "dt_bias": (hv,)}
    for role, shape in expected.items():
        if role in shapes and shapes[role] != shape:
            return Slot.of(f"rejected_shape_or_align:fla_gdn_{role}")
    return EMPTY_SLOT


def _check_sharedkv_shapes(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """TND query and paged ND planes of the A3 vLLM-Ascend wrapper at a28bbccfd."""
    shapes = {p.role: p.shape for p in query.operands}
    used = shapes["seqused_kv"]
    if len(used) != 1 or not used[0] or shapes["cu_seqlens_q"] != (used[0] + 1,):
        return Slot.of("rejected_shape_or_align:sharedkv_request_lengths")
    metadata = (_SHAREDKV_METADATA_WORDS,)
    if entry.abi_id == cann_symbols.SparseAttnSharedkvMetadata:
        if query.outputs[0].shape != metadata:
            return Slot.of("rejected_shape_or_align:sharedkv_metadata_output")
        return EMPTY_SLOT
    q = shapes["q"]
    if len(q) != _RANK_3D or min(q) <= 0 or shapes["sinks"] != (q[1],) or shapes["metadata"] != metadata:
        return Slot.of("rejected_shape_or_align:sharedkv_query")
    if query.outputs[0].shape != q or query.outputs[1].shape not in {(0,), (*q[:-1], 1)}:
        return Slot.of("rejected_shape_or_align:sharedkv_returns")
    for plane in ("ori", "cmp"):
        if plane + "_kv" not in shapes:
            continue
        cache = shapes[plane + "_kv"]
        table = shapes[plane + "_block_table"]
        if (len(cache) != _RANK_4D or min(cache) < 1 or cache[-2:] != (1, q[-1])
                or cache[1] > _SHAREDKV_PAGE_MAX or cache[1] % _SHAREDKV_PAGE_ALIGN
                or len(table) != _RANK_2D or table[0] != used[0] or table[1] < 1):
            return Slot.of(f"rejected_shape_or_align:sharedkv_{plane}_pages")
    if "cmp_sparse_indices" in shapes:
        indices = shapes["cmp_sparse_indices"]
        if len(indices) != _RANK_3D or indices[:2] != (q[0], 1) or indices[2] < 1:
            return Slot.of("rejected_shape_or_align:sharedkv_indices")
    return EMPTY_SLOT


def _check_text_gated_residual_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce ``aclnnTextGatedResidual`` rank, uint32 bounds, and channel-divisor contracts."""
    x_s, wd_s, wu_s = query.operands[0].shape, query.operands[1].shape, query.operands[2].shape
    if len(x_s) != _RANK_3D or len(wd_s) != _RANK_2D or len(wu_s) != _RANK_2D:
        return Slot.of(f"rejected_shape_or_align:text_gated_residual_rank_invalid:x={x_s},wd={wd_s},wu={wu_s}")
    b_dim, s_dim, d_dim = x_s[0], x_s[1], x_s[2]
    r_dim = wd_s[0]
    if d_dim <= 0 or r_dim <= 0 or wd_s[1] != d_dim or wu_s[0] != d_dim or wu_s[1] != r_dim:
        return Slot.of(f"rejected_shape_or_align:text_gated_residual_dim_mismatch:x={x_s},wd={wd_s},wu={wu_s}")
    if (b_dim > _UINT32_MAX or s_dim > _UINT32_MAX or d_dim > _UINT32_MAX
            or r_dim > _UINT32_MAX or b_dim * s_dim > _UINT32_MAX):
        return Slot.of(f"rejected_shape_or_align:text_gated_residual_uint32_overflow:b={b_dim},s={s_dim},d={d_dim},r={r_dim}")
    if not query.outputs:
        return EMPTY_SLOT
    m_s = query.outputs[0].shape
    if len(m_s) != _RANK_3D or m_s[0] != b_dim or m_s[1] != s_dim or m_s[2] <= 0:
        return Slot.of(f"rejected_shape_or_align:text_gated_residual_mixed_shape_invalid:x={x_s},mixed={m_s}")
    params = dict(query.activation_params)
    if "channels" in params:
        raw_ch = params["channels"]
        if raw_ch <= 0 or raw_ch != int(raw_ch) or int(raw_ch) > _UINT32_MAX:
            return Slot.of(f"rejected_shape_or_align:text_gated_residual_channels_invalid:{raw_ch}")
        channels = int(raw_ch)
        if d_dim % channels != 0 or m_s[2] != d_dim // channels:
            return (
                Slot.of(f"rejected_shape_or_align:text_gated_residual_mixed_channels_mismatch:"
                f"d={d_dim},channels={channels},mixed={m_s}")
            )
    elif d_dim % m_s[2] != 0:
        return Slot.of(f"rejected_shape_or_align:text_gated_residual_mixed_not_divisor:d={d_dim},mixed={m_s}")
    return EMPTY_SLOT


def _check_mla_prolog_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce MLA prolog ``weight_uk``, KV/KR cache rank, and query output shape contracts."""
    w_uk = _resolve_port_by_roles(query.operands, ("weight_uk",), -1)
    if w_uk.present and (len(w_uk.value.shape) != _RANK_3D or any(dim <= 0 for dim in w_uk.value.shape)):
        return Slot.of(f"rejected_shape_or_align:mla_prolog_weight_uk_must_be_3d_nd:got={w_uk.value.shape}")
    kv_ref = _resolve_port_by_roles(query.operands, ("kv_cache_ref",), -1)
    if kv_ref.present and len(kv_ref.value.shape) not in {_RANK_3D, _RANK_4D}:
        return Slot.of(f"rejected_shape_or_align:mla_prolog_kv_cache_must_be_3d_or_4d:got={len(kv_ref.value.shape)}D")
    kr_ref = _resolve_port_by_roles(query.operands, ("kr_cache_ref",), -1)
    if kr_ref.present and len(kr_ref.value.shape) not in {1, _RANK_3D, _RANK_4D}:
        return Slot.of(f"rejected_shape_or_align:mla_prolog_kr_cache_rank_invalid:got={len(kr_ref.value.shape)}D")
    tok_x = _resolve_port_by_roles(query.operands, ("token_x",), 0)
    if tok_x.present and w_uk.present and query.outputs and len(tok_x.value.shape) in {_RANK_2D, _RANK_3D}:
        exp_q = (*tok_x.value.shape[:-1], w_uk.value.shape[0], w_uk.value.shape[_RANK_2D])
        if query.outputs[0].shape != exp_q:
            return Slot.of(f"rejected_shape_or_align:mla_prolog_query_out_mismatch:{query.outputs[0].shape}!={exp_q}")
    return EMPTY_SLOT


def mqsmla_heads_supported(heads: int) -> bool:
    """Check the A5 shipping kernel's local query-head domain."""
    return heads >= _MQSMLA_MIN_LOCAL_HEADS and heads % _MQSMLA_HEAD_ALIGNMENT == 0


def _check_mqsmla_shapes(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce ``aclnnMixedQuantSparseFlashMla`` output and compressed KV record widths."""
    q_p = _resolve_port_by_roles(query.operands, ("q",), 0)
    if entry.device_arch == "A5" and entry.abi_id == cann_symbols.MixedQuantSparseFlashMla:
        heads = q_p.value.shape[-2] if q_p.present and len(q_p.value.shape) >= _RANK_3D else 0
        if not mqsmla_heads_supported(heads):
            return Slot.of(f"rejected_shape_or_align:mqsmla_local_q_heads={heads}:requires_n1_ge_64_aligned_16")
    if q_p.present and query.outputs and query.outputs[0].shape != q_p.value.shape:
        return Slot.of(f"rejected_shape_or_align:mqsmla_out_shape_mismatch:{query.outputs[0].shape}!={q_p.value.shape}")
    for role_name in ("ori_kv", "cmp_kv"):
        kv_p = _resolve_port_by_roles(query.operands, (role_name,), -1)
        if not kv_p.present:
            continue
        exp_dim = _MQSMLA_QUANT_RECORD_DIMS.get(kv_p.value.quant_mode.lower())
        if exp_dim is not None and (not kv_p.value.shape or kv_p.value.shape[-1] != exp_dim):
            return Slot.of(f"rejected_shape_or_align:mqsmla_{role_name}_width_mismatch:{kv_p.value.shape}_expected_last={exp_dim}")
    return EMPTY_SLOT


def _check_mx_quant_epilogue_shapes(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce MX micro-scaling epilogue scale-shape equations (4/6 and dual-level CATLASS MX)."""
    if entry.abi_id == "QuantFourOverSixA5" and len(query.outputs) >= _RANK_2D:
        x_s = query.operands[0].shape
        sc_s = query.outputs[1].shape
        if x_s:
            blocks = (x_s[-1] + _MX_BLOCK_SIZE - 1) // _MX_BLOCK_SIZE
            aligned = (blocks + _MX_SCALE_ALIGN - 1) // _MX_SCALE_ALIGN
            exp_sc = (*x_s[:-1], aligned, _MX_SCALE_ALIGN)
            if sc_s != exp_sc:
                return Slot.of(f"rejected_shape_or_align:quant_46_mxscale_shape_mismatch:{sc_s}!={exp_sc}")
    if entry.abi_id == "catlass_epilogue_dual_level_quant_mx" and len(query.outputs) >= _RANK_3D:
        x_s = query.operands[0].shape
        y_s, sc1_s, sc2_s = query.outputs[0].shape, query.outputs[1].shape, query.outputs[_RANK_2D].shape
        if x_s:
            n_dim = x_s[-1]
            if n_dim <= 0:
                return Slot.of(f"rejected_shape_or_align:catlass_mx_x_width_invalid:x={x_s}")
            if y_s != x_s:
                return Slot.of(f"rejected_shape_or_align:catlass_mx_y_shape_mismatch:{y_s}!={x_s}")
            exp_sc1_cols = max(1, (n_dim + _DUAL_LEVEL_MX_SCALE1_BLOCK - 1) // _DUAL_LEVEL_MX_SCALE1_BLOCK)
            exp_sc1 = (*x_s[:-1], exp_sc1_cols)
            if sc1_s != exp_sc1:
                return Slot.of(f"rejected_shape_or_align:catlass_mx_scale1_mismatch:{sc1_s}!={exp_sc1}_for_x={x_s}")
            sc2_blocks = max(1, (n_dim + _MX_BLOCK_SIZE - 1) // _MX_BLOCK_SIZE)
            exp_sc2_cols = ((sc2_blocks + _MX_SCALE_ALIGN - 1) // _MX_SCALE_ALIGN) * _MX_SCALE_ALIGN
            exp_sc2 = (*x_s[:-1], exp_sc2_cols)
            if sc2_s != exp_sc2:
                return Slot.of(f"rejected_shape_or_align:catlass_mx_scale2_mismatch:{sc2_s}!={exp_sc2}_for_x={x_s}")
    return EMPTY_SLOT


def _check_kv_compress_and_rotary_fusion_shapes(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce KV compression, inplace rotary, and MindIE-SD norm+RoPE concat shape contracts."""
    if entry.abi_id == cann_symbols.KvCompressEpilog and query.operands:
        cache_s = query.operands[0].shape
        min_w = _KV_COMPRESS_MIN_ARCH35 if entry.device_arch == "A5" else _KV_COMPRESS_MIN_ARCH22
        if len(cache_s) != _RANK_4D or cache_s[_RANK_3D] < min_w:
            return Slot.of(f"rejected_shape_or_align:kv_compress_cache_invalid:{cache_s}:min_width={min_w}")
        if query.outputs and query.outputs[0].shape != cache_s:
            return Slot.of(f"rejected_shape_or_align:kv_compress_out_mismatch:{query.outputs[0].shape}!={cache_s}")
    if (entry.abi_id == "InplacePartialRotaryMul" and query.operands and query.outputs
            and query.outputs[0].shape != query.operands[0].shape):
        return Slot.of(f"rejected_shape_or_align:inplace_rotary_shape_mismatch:{query.outputs[0].shape}!={query.operands[0].shape}")
    if entry.abi_id == "RmsNormRopeConcatFused" and len(query.operands) >= _RANK_3D:
        q_s, k_s, v_s = query.operands[0].shape, query.operands[1].shape, query.operands[_RANK_2D].shape
        if len(q_s) != _RANK_4D or len(k_s) != _RANK_4D or len(v_s) != _RANK_4D:
            return Slot.of(f"rejected_shape_or_align:norm_rope_concat_must_be_4d:q={q_s},k={k_s},v={v_s}")
        if not (q_s[_RANK_2D] == k_s[_RANK_2D] == v_s[_RANK_2D]):
            return Slot.of(f"rejected_shape_or_align:norm_rope_concat_head_mismatch:q={q_s[_RANK_2D]},k={k_s[_RANK_2D]},v={v_s[_RANK_2D]}")
    return EMPTY_SLOT


def _check_catlass_ffn_shapes(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Enforce ``CatlassMatmulAddFfn`` fused two-GEMM FFN dimension equations."""
    x_s, w1_s, w2_s = query.operands[0].shape, query.operands[1].shape, query.operands[_RANK_2D].shape
    if len(x_s) < _RANK_2D or len(w1_s) != _RANK_2D or len(w2_s) != _RANK_2D:
        return Slot.of(f"rejected_shape_or_align:eagle_ffn_rank_invalid:x={x_s},w1={w1_s},w2={w2_s}")
    is_swiglu = query.activation_kind == "swiglu"
    canon_ok = (
        x_s[-1] == w1_s[0]
        and ((w1_s[1] % _EVEN_DIVISOR == 0 and w1_s[1] // _EVEN_DIVISOR == w2_s[0]) if is_swiglu else (w1_s[1] == w2_s[0]))
        and (not query.outputs or query.outputs[0].shape == (*x_s[:-1], w2_s[1]))
    )
    linear_ok = (
        x_s[-1] == w1_s[1]
        and ((w1_s[0] % _EVEN_DIVISOR == 0 and w1_s[0] // _EVEN_DIVISOR == w2_s[1]) if is_swiglu else (w1_s[0] == w2_s[1]))
        and (not query.outputs or query.outputs[0].shape == (*x_s[:-1], w2_s[0]))
    )
    if not (canon_ok or linear_ok):
        return Slot.of(f"rejected_shape_or_align:eagle_ffn_dim_mismatch:x={x_s},w1={w1_s},w2={w2_s},act={query.activation_kind}")
    return EMPTY_SLOT


def _check_extended_shape_constraints(
    entry: ProbedAbiEntry,
    query: AbiQueryKey,
    act_port: Slot[OperandPortSig],
    wt_port: Slot[OperandPortSig],
) -> Slot[str]:
    """Enforce extended typed ``AbiShapeConstraints`` (head/rope/kv_heads/experts/layout/rank)."""
    sc = entry.shape_constraints
    if sc.head_dim_allowed_set:
        q_port = _resolve_port_by_roles(query.operands, _HEAD_DIM_PORT_ROLES, 0)
        if not q_port.present or not q_port.value.shape or q_port.value.shape[-1] not in sc.head_dim_allowed_set:
            got = q_port.value.shape[-1] if (q_port.present and q_port.value.shape) else 0
            return Slot.of(f"rejected_shape_or_align:head_dim={got}_not_in_{sorted(sc.head_dim_allowed_set)}")
    if sc.rope_dim_allowed_set and query.qk_rope_head_dim not in sc.rope_dim_allowed_set:
        return (
            Slot.of(f"rejected_shape_or_align:rope_dim={query.qk_rope_head_dim}"
            f"_not_in_{sorted(sc.rope_dim_allowed_set)}")
        )
    if sc.kv_heads_allowed_set:
        kv_port = _resolve_port_by_roles(query.operands, _KV_HEAD_PORT_ROLES, -1)
        if kv_port.present and (
            len(kv_port.value.shape) < _RANK_3D or kv_port.value.shape[-2] not in sc.kv_heads_allowed_set
        ):
            got = kv_port.value.shape[-2] if len(kv_port.value.shape) >= _RANK_3D else 0
            return Slot.of(f"rejected_shape_or_align:kv_heads={got}_not_in_{sorted(sc.kv_heads_allowed_set)}")
    if sc.max_experts > 0:
        if query.moe_expert_num > sc.max_experts:
            return Slot.of(f"rejected_shape_or_align:experts={query.moe_expert_num}>max_experts={sc.max_experts}")
        if (entry.abi_id in _MOE_GATING_TOPK_IDS
                and query.operands
                and len(query.operands[0].shape) == _RANK_2D
                and query.operands[0].shape[1] > sc.max_experts):
            return Slot.of(f"rejected_shape_or_align:experts={query.operands[0].shape[1]}>max_experts={sc.max_experts}")
        if (entry.role == "moe_grouped_matmul"
                and wt_port.present
                and len(wt_port.value.shape) >= _RANK_3D
                and wt_port.value.shape[0] > sc.max_experts):
            return Slot.of(f"rejected_shape_or_align:experts={wt_port.value.shape[0]}>max_experts={sc.max_experts}")
    if sc.required_layout_b and wt_port.present and wt_port.value.layout != sc.required_layout_b:
        return Slot.of(f"rejected_shape_or_align:layout_b={wt_port.value.layout}!=required={sc.required_layout_b}")
    if not sc.allow_ungated_activation and not query.is_act_and_mul:
        return Slot.of(f"rejected_dtype:ungated_activation_forbidden:{entry.entry_id}")
    if (sc.last_axis_divisibility > 0 and act_port.present and act_port.value.shape
            and act_port.value.shape[-1] % sc.last_axis_divisibility):
        return (
            Slot.of(f"rejected_shape_or_align:last_axis={act_port.value.shape[-1]}"
            f"_not_div_by_{sc.last_axis_divisibility}")
        )
    if sc.rank_range != (0, 0) and act_port.present:
        lo, hi = sc.rank_range
        rank = len(act_port.value.shape)
        if rank < lo or (hi > 0 and rank > hi):
            return Slot.of(f"rejected_shape_or_align:rank={rank}_outside_{sc.rank_range}")
    return EMPTY_SLOT


def _check_shape_constraints(
    entry: ProbedAbiEntry, query: AbiQueryKey,
) -> Slot[str]:
    op_err = dispatch_operator_abi_validators(entry, query)
    if op_err.present:
        return op_err
    sc = entry.shape_constraints
    m_dim, k_dim, n_dim = _extract_mkn(query)
    comm_err = _check_comm_bytes_cap(entry, query, m_dim, k_dim, n_dim)
    if comm_err.present:
        return comm_err
    if sc.k_min > 0 and k_dim > 0 and k_dim < sc.k_min:
        return Slot.of(f"rejected_shape_or_align:k={k_dim}<k_min={sc.k_min}")
    if sc.k_max_exclusive > 0 and k_dim >= sc.k_max_exclusive:
        return Slot.of(f"rejected_shape_or_align:k={k_dim}>=k_max={sc.k_max_exclusive}")
    if sc.n_max_inclusive > 0 and n_dim > sc.n_max_inclusive:
        return Slot.of(f"rejected_shape_or_align:n={n_dim}>n_max={sc.n_max_inclusive}")
    if sc.require_even_n and n_dim > 0 and (n_dim % _EVEN_DIVISOR) != 0:
        return Slot.of(f"rejected_shape_or_align:odd_n={n_dim}")
    has_fp4 = any(_norm_dtype(o.dtype) in _FP4_DTYPES for o in query.operands)
    if sc.require_even_k_for_fp4 and has_fp4 and k_dim > 0 and (k_dim % _EVEN_DIVISOR) != 0:
        return Slot.of(f"rejected_shape_or_align:fp4_odd_k={k_dim}")
    act_port = _resolve_port_by_roles(query.operands, _ACTIVATION_PORT_ROLES, 0)
    wt_port = _resolve_port_by_roles(query.operands, _WEIGHT_PORT_ROLES, 1, exclude=act_port)
    if (sc.require_even_n_for_fp4_transb and has_fp4
            and wt_port.present and wt_port.value.transposed
            and n_dim > 0 and (n_dim % _EVEN_DIVISOR) != 0):
        return Slot.of(f"rejected_shape_or_align:fp4_transb_odd_n={n_dim}")
    if sc.require_m_divisible_by_ws and m_dim > 0 and (m_dim % query.world_size) != 0:
        return Slot.of(f"rejected_shape_or_align:m={m_dim}_not_divisible_by_ws={query.world_size}")
    if sc.hidden_allowed_set and k_dim > 0 and k_dim not in sc.hidden_allowed_set:
        return Slot.of(f"rejected_shape_or_align:hidden={k_dim}_not_in_{sorted(sc.hidden_allowed_set)}")
    if sc.hidden_range != (0, 0) and k_dim > 0:
        lo, hi = sc.hidden_range
        if k_dim < lo or (hi > 0 and k_dim > hi):
            return Slot.of(f"rejected_shape_or_align:hidden={k_dim}_outside_{sc.hidden_range}")
    if sc.hidden_divisibility > 0 and k_dim > 0 and (k_dim % sc.hidden_divisibility) != 0:
        return Slot.of(f"rejected_shape_or_align:hidden={k_dim}_not_div_by_{sc.hidden_divisibility}")
    if sc.inter_min > 0 and n_dim > 0 and n_dim < sc.inter_min:
        return Slot.of(f"rejected_shape_or_align:inter={n_dim}<inter_min={sc.inter_min}")
    if sc.inter_max > 0 and n_dim > sc.inter_max:
        return Slot.of(f"rejected_shape_or_align:inter={n_dim}>inter_max={sc.inter_max}")
    if sc.inter_divisibility > 0 and n_dim > 0 and (n_dim % sc.inter_divisibility) != 0:
        return Slot.of(f"rejected_shape_or_align:inter={n_dim}_not_div_by_{sc.inter_divisibility}")
    if sc.topk_range != (0, 0) and query.top_k > 0:
        lo, hi = sc.topk_range
        if query.top_k < lo or (hi > 0 and query.top_k > hi):
            return Slot.of(f"rejected_shape_or_align:topk={query.top_k}_outside_{sc.topk_range}")
    if sc.max_shared_experts_per_rank >= 0 and query.shared_experts_per_rank > sc.max_shared_experts_per_rank:
        return (
            Slot.of(f"rejected_shape_or_align:shared_experts={query.shared_experts_per_rank}"
            f">max={sc.max_shared_experts_per_rank}")
        )
    return _check_extended_shape_constraints(entry, query, act_port, wt_port)


def _check_m10_legality(query: AbiQueryKey) -> Slot[str]:
    """Enforce hardware-verified M10 structural legality constraints."""
    if query.abi_id == cann_symbols.PoolKeyIndexer and query.dcp_size != 1:
        return Slot.of(f"rejected_shape_or_align:m10_kpool_requires_dcp_eq_1:dcp={query.dcp_size}")
    if (query.abi_id in _SPARSE_FLASH_MLA_IDS
            and query.soc_arch in {"A2", "A3"}
            and _norm_dtype(query.kv_cache_dtype) == "int8"):
        return Slot.of(f"rejected_dtype:m10_sparse_flash_mla_{query.soc_arch}_forbids_int8_kv")
    if (query.activation_kind == "relu2"
            and not query.is_act_and_mul
            and query.abi_id in _MOE_ACT_AND_MUL_ABIS):
        return Slot.of("rejected_dtype:m10_moe_requires_is_act_and_mul")
    return EMPTY_SLOT


def _check_m10_legality_validator(_entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Adapter binding ``_check_m10_legality`` to ``OperatorAbiValidator``."""
    return _check_m10_legality(query)


class OperatorAbiValidator(Protocol):
    """Pluggable software-ABI validator for a single ``(ProbedAbiEntry, AbiQueryKey)`` pair."""

    def __call__(self, entry: ProbedAbiEntry, query: AbiQueryKey, /) -> Slot[str]: ...


@dataclass(frozen=True, slots=True)
class RegisteredAbiValidator:
    """Named per-family operator software-ABI validator guarded by a deterministic predicate."""

    name: str
    family_key: str
    predicate: Callable[[ProbedAbiEntry, AbiQueryKey], bool]
    validator: OperatorAbiValidator

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("abi_validator_name_required")
        if not isinstance(self.family_key, str) or not self.family_key.strip():
            raise ModelingError(f"abi_validator_family_key_required:{self.name}")
        if not callable(self.predicate) or not callable(self.validator):
            raise ModelingError(f"abi_validator_callable_required:{self.name}")


_ABI_VALIDATOR_REGISTRY: list[RegisteredAbiValidator] = []


def register_abi_validator(spec: RegisteredAbiValidator) -> None:
    """Register one operator software-ABI validator in deterministic dispatch order."""
    if not isinstance(spec, RegisteredAbiValidator):
        raise ModelingError(f"abi_validator_spec_invalid:{type(spec).__name__}")
    if any(existing.name == spec.name for existing in _ABI_VALIDATOR_REGISTRY):
        raise ModelingError(f"abi_validator_duplicate_name:{spec.name}")
    _ABI_VALIDATOR_REGISTRY.append(spec)


def registered_abi_validators() -> tuple[RegisteredAbiValidator, ...]:
    """Return the immutable snapshot of registered operator software-ABI validators."""
    return tuple(_ABI_VALIDATOR_REGISTRY)


def dispatch_operator_abi_validators(entry: ProbedAbiEntry, query: AbiQueryKey) -> Slot[str]:
    """Dispatch all registered operator software-ABI validators whose predicate matches."""
    for spec in _ABI_VALIDATOR_REGISTRY:
        if spec.predicate(entry, query):
            err = spec.validator(entry, query)
            if err.present:
                return err
    return EMPTY_SLOT


def _register_builtin_abi_validators() -> None:
    builtins = (
        RegisteredAbiValidator(
            name="m10_legality",
            family_key="m10_legality",
            predicate=lambda _e, q: bool(
                q.abi_id == cann_symbols.PoolKeyIndexer
                or q.abi_id in _SPARSE_FLASH_MLA_IDS
                or q.abi_id in _MOE_ACT_AND_MUL_ABIS
            ),
            validator=_check_m10_legality_validator,
        ),
        RegisteredAbiValidator(
            name="matmul_shape_equations",
            family_key="matmul",
            predicate=lambda e, q: e.role in _MATMUL_ROLES and len(q.operands) >= _RANK_2D,
            validator=_check_matmul_shape_equations,
        ),
        RegisteredAbiValidator(
            name="weight_only_int4_antiquant",
            family_key="matmul",
            predicate=lambda e, _q: e.abi_id == cann_symbols.WeightQuantBatchMatmulV2,
            validator=_check_weight_only_int4_antiquant,
        ),
        RegisteredAbiValidator(
            name="collective_shape_equations",
            family_key="collective",
            predicate=lambda e, q: e.role == "collective" and bool(q.operands) and bool(q.outputs),
            validator=_check_collective_shape_equations,
        ),
        RegisteredAbiValidator(
            name="megamoe_constraints",
            family_key="megamoe",
            predicate=lambda e, _q: e.abi_id == cann_symbols.MegaMoe,
            validator=_check_megamoe_constraints,
        ),
        RegisteredAbiValidator(
            name="dispatch_v2_shapes",
            family_key="moe_dispatch",
            predicate=lambda e, _q: e.abi_id == cann_symbols.MoeDistributeDispatchV2,
            validator=_check_dispatch_v2_shapes,
        ),
        RegisteredAbiValidator(
            name="moe_gating_topk_shapes",
            family_key="moe_routing",
            predicate=lambda e, q: e.abi_id in _MOE_GATING_TOPK_IDS and bool(q.operands),
            validator=_check_moe_gating_topk_shapes,
        ),
        RegisteredAbiValidator(
            name="moe_token_permute_shapes",
            family_key="moe_routing",
            predicate=lambda e, q: (
                e.abi_id == cann_symbols.MoeTokenPermute
                and len(q.operands) >= _RANK_2D
                and len(q.outputs) >= _RANK_2D
            ),
            validator=_check_moe_token_permute_shapes,
        ),
        RegisteredAbiValidator(
            name="fla_gdn_shapes",
            family_key="linear_attention",
            predicate=lambda e, _q: e.abi_id == cann_symbols.RecurrentGatedDeltaRuleV2,
            validator=_check_fla_gdn_shapes,
        ),
        RegisteredAbiValidator(
            name="sharedkv_shapes",
            family_key="sharedkv",
            predicate=lambda e, _q: e.abi_id in {cann_symbols.SparseAttnSharedkv, cann_symbols.SparseAttnSharedkvMetadata},
            validator=_check_sharedkv_shapes,
        ),
        RegisteredAbiValidator(
            name="text_gated_residual_shapes",
            family_key="residual_fusion",
            predicate=lambda e, q: e.abi_id == cann_symbols.TextGatedResidual and len(q.operands) >= _RANK_3D,
            validator=_check_text_gated_residual_shapes,
        ),
        RegisteredAbiValidator(
            name="mla_prolog_shapes",
            family_key="mla",
            predicate=lambda e, _q: e.abi_id in _MLA_PROLOG_WEIGHT_UK_IDS,
            validator=_check_mla_prolog_shapes,
        ),
        RegisteredAbiValidator(
            name="mqsmla_shapes",
            family_key="mla",
            predicate=lambda e, _q: e.abi_id == cann_symbols.MixedQuantSparseFlashMla,
            validator=_check_mqsmla_shapes,
        ),
        RegisteredAbiValidator(
            name="mx_quant_epilogue_shapes",
            family_key="quantization",
            predicate=lambda e, q: e.abi_id in _MX_QUANT_EPILOGUE_IDS and bool(q.operands),
            validator=_check_mx_quant_epilogue_shapes,
        ),
        RegisteredAbiValidator(
            name="kv_compress_and_rotary_fusion_shapes",
            family_key="attention_fusion",
            predicate=lambda e, _q: e.abi_id in _ATTN_FUSION_SHAPE_IDS,
            validator=_check_kv_compress_and_rotary_fusion_shapes,
        ),
        RegisteredAbiValidator(
            name="catlass_ffn_shapes",
            family_key="ffn_fusion",
            predicate=lambda e, q: e.abi_id == "CatlassMatmulAddFfn" and len(q.operands) >= _RANK_3D,
            validator=_check_catlass_ffn_shapes,
        ),
    )
    for spec in builtins:
        register_abi_validator(spec)


_register_builtin_abi_validators()


def _query_dtype_summary(query: AbiQueryKey) -> tuple[str, str, str]:
    act_port = _resolve_port_by_roles(query.operands, _ACTIVATION_PORT_ROLES, 0)
    wt_port = _resolve_port_by_roles(query.operands, _WEIGHT_PORT_ROLES, 1, exclude=act_port)
    act_dtype = act_port.value.dtype if act_port.present else "bf16"
    wt_dtype = wt_port.value.dtype if wt_port.present else act_dtype
    quant_mode = act_port.value.quant_mode if act_port.present else "dense"
    return act_dtype, wt_dtype, quant_mode


def _find_manifest_binding(
    entry: ProbedAbiEntry, bindings: tuple[ManifestBinding, ...],
) -> Slot[ManifestBinding]:
    for binding in bindings:
        if binding.mechanism_id == entry.required_mechanism_id:
            return Slot.of(binding)
    return EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class VersionedAbiSnapshot:
    """Release and provider selection with the original catalog seal."""

    catalog: AbiCatalogSnapshot
    cann_version: CannVersionSpec
    entries: tuple[ProbedAbiEntry, ...]


def _release_for_catalog(version: str, catalog: AbiCatalogSnapshot) -> CannVersionSpec:
    if version == catalog.stack_or_cann_version:
        version = version.removeprefix("cann-").partition("+")[0]
    return parse_cann_version(version)


def _migrate_legacy_catalog(snapshot: AbiCatalogSnapshot) -> AbiCatalogSnapshot:
    if snapshot.schema_version == ABI_MATRIX_SCHEMA:
        return snapshot
    release = _release_for_catalog(snapshot.stack_or_cann_version, snapshot)
    entries = []
    for entry in snapshot.entries:
        if entry.available_on_device and entry.backend_kind in {"third_party_wheel", "tilelang", "catlass"}:
            raise ModelingError(f"abi_legacy_provider_evidence_missing:{entry.entry_id}")
        entries.append(replace(entry, min_cann_version=Slot.of(release), max_cann_version=Slot.of(release),
                               verified_cann_versions=(release,)))
    return AbiCatalogSnapshot.create(
        snapshot.device_arch, snapshot.sku_id, snapshot.stack_or_cann_version, tuple(entries),
        schema_version=ABI_MATRIX_SCHEMA,
    )


def _validate_legacy_matrix_rows(legacy: AbiCatalogSnapshot, matrix: AbiCatalogSnapshot) -> None:
    if (legacy.sku_id, legacy.stack_or_cann_version) != (matrix.sku_id, matrix.stack_or_cann_version):
        raise ModelingError(f"abi_legacy_matrix_identity_mismatch:{legacy.device_arch}")
    rows = {entry.entry_id: entry for entry in matrix.entries}
    for entry in legacy.entries:
        migrated = rows.get(entry.entry_id)
        if migrated is None or replace(migrated, min_cann_version=EMPTY_SLOT, max_cann_version=EMPTY_SLOT,
                                        verified_cann_versions=(), optional_provider_pkg=EMPTY_SLOT) != entry:
            raise ModelingError(f"abi_legacy_matrix_row_mismatch:{legacy.device_arch}:{entry.entry_id}")


class ProbedAbiRegistry:
    """Read-only sealed registry of CANN and non-CANN hardware-usable Ascend ABIs."""

    def __init__(
        self,
        snapshots: Mapping[str, AbiCatalogSnapshot],
        *,
        version: int = 0,
        in_process_archs: frozenset[str] = frozenset(),
    ) -> None:
        if not snapshots:
            raise ModelingError("abi_registry_empty_snapshots")
        self._version = version
        self._in_process_archs = in_process_archs
        self._snapshots: dict[str, AbiCatalogSnapshot] = {}
        self._by_symbol: dict[tuple[str, str], list[ProbedAbiEntry]] = {}
        for raw_arch, snap in snapshots.items():
            arch = _norm_arch(raw_arch)
            if snap.device_arch != arch:
                raise ModelingError(f"abi_registry_arch_key_mismatch:{arch}!={snap.device_arch}")
            snap.verify_seal(snap.payload_sha256)
            snap = _migrate_legacy_catalog(snap)
            if arch in self._snapshots:
                raise ModelingError(f"abi_registry_duplicate_arch:{arch}")
            self._snapshots[arch] = snap
            seen_ids: set[str] = set()
            for entry in snap.entries:
                if entry.device_arch != arch:
                    raise ModelingError(f"abi_catalog_arch_mismatch:{entry.entry_id}:{entry.device_arch}!={arch}")
                if entry.entry_id in seen_ids:
                    raise ModelingError(f"abi_registry_duplicate_entry_id:{arch}:{entry.entry_id}")
                seen_ids.add(entry.entry_id)
                if entry.available_on_device and entry.backend_kind not in HARDWARE_USABLE_ABI_BACKENDS:
                    raise ModelingError(f"abi_registry_non_hw_backend:{entry.entry_id}")
                if entry.available_on_device and not entry.allowed_output_tuples:
                    raise ModelingError(f"abi_registry_missing_output_tuples:{entry.entry_id}")
                if entry.allowed_output_tuples and len(entry.allowed_output_tuples) != len(entry.dtype_tuple):
                    raise ModelingError(
                        f"abi_registry_unpaired_io_tuples:{entry.entry_id}:"
                        f"in={len(entry.dtype_tuple)}!=out={len(entry.allowed_output_tuples)}"
                    )
                self._index_entry(arch, entry)

    def _index_entry(self, arch: str, entry: ProbedAbiEntry) -> None:
        for key in {entry.abi_id, entry.symbol_or_kernel}:
            if key:
                self._by_symbol.setdefault((arch, key), []).append(entry)

    @classmethod
    def from_directory(cls, abi_dir: Slot[Path] = EMPTY_SLOT) -> ProbedAbiRegistry:
        directory = abi_dir.value_or(default_abi_dir())
        manifest = _read_abi_json(directory / _DEFAULT_MANIFEST_FILENAME, "manifest")
        catalogs = _load_manifest_catalogs(directory, manifest)
        if "legacy_catalog" in manifest:
            for arch, legacy in _load_manifest_catalogs(directory, wire_mapping(manifest["legacy_catalog"], "abi_legacy_catalog_invalid")).items():
                if arch not in catalogs:
                    raise ModelingError(f"abi_legacy_matrix_arch_missing:{arch}")
                _validate_legacy_matrix_rows(legacy, catalogs[arch])
        return cls(catalogs)

    @property
    def version(self) -> int:
        return self._version

    @property
    def archs(self) -> frozenset[str]:
        return frozenset(self._snapshots)

    def get_snapshot(self, device_arch: str) -> AbiCatalogSnapshot:
        arch = _norm_arch(device_arch)
        snap = self._snapshots.get(arch)
        if snap is None:
            raise ModelingError(f"abi_registry_arch_not_loaded:{arch}")
        return snap

    def catalog_source_ref(self, device_arch: str) -> str:
        catalog = self.get_snapshot(device_arch)
        arch = catalog.device_arch
        origin = (f"abi-registry:{arch}" if arch in self._in_process_archs
                  else f"sim/_data/abi/cann_abi_matrix_{arch.lower()}.json")
        return f"{origin}#sha256={catalog.payload_sha256}"

    def snapshot_for(
        self,
        soc_arch: str,
        cann_version: str | CannVersionSpec,
        *,
        installed_providers: frozenset[str] = frozenset(),
    ) -> VersionedAbiSnapshot:
        """Select available entries for a release and its installed optional wheels."""
        catalog = self.get_snapshot(soc_arch)
        version = _release_for_catalog(cann_version, catalog) if isinstance(cann_version, str) else cann_version
        entries = tuple(
            entry for entry in catalog.entries
            if entry.available_on_device
            and entry.supports_cann_version(version)
            and (not entry.optional_provider_pkg.present or entry.optional_provider_pkg.value in installed_providers)
        )
        return VersionedAbiSnapshot(catalog, version, entries)

    def lookup(
        self,
        symbol: str,
        device_arch: str,
        *,
        version: Slot[str] = EMPTY_SLOT,
        role: Slot[str] = EMPTY_SLOT,
        dtype_tuple: Slot[Sequence[str]] = EMPTY_SLOT,
        available_only: bool = True,
        installed_providers: frozenset[str] = frozenset(),
    ) -> tuple[ProbedAbiEntry, ...]:
        """Return all entries keyed by ``(symbol, device_arch, version, role, dtype_tuple)``."""
        arch = _norm_arch(device_arch)
        candidates = self._by_symbol.get((arch, symbol), [])
        release = _release_for_catalog(version.value, self.get_snapshot(arch)) if version.present else None
        eligible = None
        if release is not None and available_only:
            eligible = {
                entry.entry_id for entry in self.snapshot_for(arch, release, installed_providers=installed_providers).entries
            }
        out: list[ProbedAbiEntry] = []
        seen: set[str] = set()
        for entry in candidates:
            if entry.entry_id in seen:
                continue
            seen.add(entry.entry_id)
            if available_only and not entry.available_on_device:
                continue
            if eligible is not None and entry.entry_id not in eligible:
                continue
            if eligible is None and release is not None and not entry.supports_cann_version(release):
                continue
            if role.present and entry.role != role.value:
                continue
            if dtype_tuple.present and not _matches_plain_dtype_tuple(entry.dtype_tuple, dtype_tuple.value):
                continue
            out.append(entry)
        return tuple(out)

    def supports_mla_prolog_v3(
        self,
        device_arch: str,
        weight_quant: str,
        *,
        input_size: int,
        q_rank: int,
        kv_rank: int,
        rope_dim: int,
        nope_dim: int,
    ) -> bool:
        """Check the canonical MLA prolog caller geometry and its joint input row."""
        if q_rank not in {1536, 2048} or (kv_rank, rope_dim) != (512, 64) or nope_dim not in {0, 128, 192}:
            return False
        dtype = _norm_dtype(weight_quant)
        if dtype in {"w8a8", "w8a8_int8", "w8a8_dynamic"}:
            dtype = "int8"
        elif dtype in {"mxfp8", "fp8"}:
            dtype = "fp8_e4m3fn"
        dtypes = (dtype, dtype, dtype, "bf16", dtype, *("bf16",) * 6)
        return any(
            input_size in entry.shape_constraints.hidden_allowed_set
            for entry in self.lookup(
                cann_symbols.MlaPrologV3WeightNz, device_arch, dtype_tuple=Slot.of(dtypes), available_only=True,
            )
            if entry.upstream_track == "merged"
        )

    def is_shipping_available(
        self,
        symbol: str,
        device_arch: str,
        *,
        role: Slot[str] = EMPTY_SLOT,
        dtype_tuple: Slot[Sequence[str]] = EMPTY_SLOT,
        activation: Slot[str] = EMPTY_SLOT,
    ) -> bool:
        """Return True iff a sealed hardware-usable merged shipping entry matches."""
        matches = self.lookup(
            symbol, device_arch, role=role, dtype_tuple=dtype_tuple, available_only=True,
        )
        act_norm = activation.value.strip().lower() if activation.present and activation.value else None
        for entry in matches:
            if entry.upstream_track != "merged":
                continue
            if act_norm is not None and act_norm not in entry.allowed_activations:
                continue
            return True
        return False

    def device_kernel_expansion(
        self,
        symbol: str,
        device_arch: str,
        *,
        version: str,
        dtype_tuple: Slot[Sequence[str]] = EMPTY_SLOT,
        installed_providers: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Return sealed 1-to-many device kernel expansion strictly from a verified matching entry."""
        arch = _norm_arch(device_arch)
        pinned_ver = str(version or "").strip()
        if not pinned_ver:
            raise ModelingError("abi_registry_version_required")
        matches = self.lookup(
            symbol, arch, version=Slot.of(pinned_ver), dtype_tuple=dtype_tuple, available_only=True,
            installed_providers=installed_providers,
        )
        exact = [
            entry for entry in matches
            if entry.symbol_or_kernel == symbol or entry.abi_id == symbol
        ]
        if not exact:
            return ()
        distinct = {entry.device_kernel_expansion for entry in exact}
        if len(distinct) == 1:
            return next(iter(distinct))
        return ()

    def known_device_kernels(self, device_arch: str) -> frozenset[str]:
        """Return all available L0 device kernel names sealed for ``device_arch``."""
        snap = self.get_snapshot(device_arch)
        return frozenset(
            k for entry in snap.entries if entry.available_on_device
            for k in entry.device_kernel_expansion
        )

    def _reject(
        self,
        query: AbiQueryKey,
        snapshot: AbiCatalogSnapshot,
        reason: str,
        *,
        entry: Slot[ProbedAbiEntry] = EMPTY_SLOT,
    ) -> AbiSupportVerdict:
        act_dtype, wt_dtype, quant_mode = _query_dtype_summary(query)
        return AbiSupportVerdict.create(
            abi_id=query.abi_id,
            status="rejected_abi",
            available_on_device=bool(entry.value.available_on_device) if entry.present else False,
            backend_kind=entry.value.backend_kind if entry.present else "logical",
            device_arch=query.soc_arch,
            stack_or_cann_version=snapshot.stack_or_cann_version,
            act_dtype=act_dtype,
            weight_dtype=wt_dtype,
            quant_mode=quant_mode,
            probe_manifest_sha256=snapshot.payload_sha256,
            engine_speedup_verified=False,
            query_digest=query.canonical_digest(),
            matched_entry_id=entry.value.entry_id if entry.present else "",
            symbol_or_kernel=entry.value.symbol_or_kernel if entry.present else "",
            pr_track=query.pr_track,
            rejection_reason=reason,
            source_ref=Slot.of(entry.value.source_ref) if entry.present else EMPTY_SLOT,
            upstream_ref=entry.value.upstream_ref if entry.present else "",
            op_plugin_ref=entry.value.op_plugin_ref if entry.present else "",
            cann_check_params_ref=entry.value.cann_check_params_ref if entry.present else "",
            device_kernel_expansion=entry.value.device_kernel_expansion if entry.present else (),
        )

    def _evaluate_entry(
        self,
        entry: ProbedAbiEntry,
        query: AbiQueryKey,
        *,
        effective_track: StackTrack,
        enabled_passes: frozenset[str],
        manifest_bindings: tuple[ManifestBinding, ...],
    ) -> tuple[Slot[str], str]:
        """Return ``(rejection_reason, proposed_pr_ref)`` for one entry."""
        if not entry.available_on_device:
            return Slot.of(f"rejected_arch:{entry.entry_id}:{entry.probe_domain_note or 'unavailable'}"), ""
        if query.model_scope not in entry.allowed_model_scopes:
            return Slot.of(f"rejected_arch:model_scope={query.model_scope}"), ""
        ok_io, io_err = _matches_joint_io_signature(entry, query.operands, query.outputs)
        if not ok_io:
            return Slot.of(io_err), ""
        if entry.symbol_or_kernel in {cann_symbols.SparseFlashAttentionVllm, cann_symbols.KvQuantSparseFlashAttentionVllm}:
            aliases = tuple(port for port in query.operands if port.role in {"key", "value"})
            if len(aliases) == 2 and aliases[0] != replace(aliases[1], role="key"):
                return Slot.of(f"rejected_shape_or_align:sparse_mla_cache_alias_mismatch:{entry.entry_id}"), ""
        if query.activation_kind != "none" and query.activation_kind not in entry.allowed_activations:
            return Slot.of(f"rejected_dtype:activation={query.activation_kind}"), ""
        if query.has_bias and (entry.require_no_bias or not entry.allow_bias):
            return Slot.of(f"rejected_dtype:bias_forbidden:{entry.entry_id}"), ""
        if entry.require_bias and not query.has_bias:
            return Slot.of(f"rejected_dtype:bias_required:{entry.entry_id}"), ""
        if query.rank_placement not in entry.allowed_rank_placements:
            return Slot.of(f"rejected_rank_domain:placement={query.rank_placement}"), ""
        if query.world_size not in entry.allowed_world_sizes:
            return Slot.of(f"rejected_rank_domain:world_size={query.world_size}"), ""
        shape_err = _check_shape_constraints(entry, query)
        if shape_err.present:
            return shape_err, ""
        if entry.required_stack_pass_id:
            if effective_track == "eager":
                return Slot.of(f"rejected_missing_pass:eager_forbids_{entry.required_stack_pass_id}"), ""
            required = _STACK_PASS_ALIASES.get(entry.required_stack_pass_id, entry.required_stack_pass_id)
            if not any(_STACK_PASS_ALIASES.get(pass_id, pass_id) == required for pass_id in enabled_passes):
                return Slot.of(f"rejected_missing_pass:{entry.required_stack_pass_id}"), ""
        if entry.upstream_track == "unmerged_pr":
            if effective_track not in {"proposed", "target"}:
                return Slot.of(f"rejected_unmerged_pr:{entry.required_mechanism_id}"), ""
            result = _find_manifest_binding(entry, manifest_bindings)
            if not result.present:
                return Slot.of(f"rejected_unmerged_pr:missing_manifest_binding:{entry.required_mechanism_id}"), ""
            binding = result.value
            pr_ref = binding.ref.strip() or binding.provenance.revision.strip() or f"{binding.mechanism_id}:{binding.state}"
            return EMPTY_SLOT, pr_ref
        return EMPTY_SLOT, ""

    def verify(
        self,
        query: AbiQueryKey,
        *,
        track_spec: Slot[StackTrackSpec] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
        engine_speedup_verified: bool = False,
        installed_providers: frozenset[str] = frozenset(),
        entry_ids: frozenset[str] | None = None,
    ) -> AbiSupportVerdict:
        """Deterministically admit or reject ``query`` against the sealed per-SoC catalog."""
        snapshot = self.get_snapshot(query.soc_arch)
        version = query.stack_or_cann_version
        try:
            release = _release_for_catalog(version, snapshot)
        except ValueError:
            return self._reject(query, snapshot, f"rejected_build_revision_mismatch:query={version}:catalog={snapshot.stack_or_cann_version}")
        candidates = tuple(
            entry for entry in self.lookup(query.abi_id, snapshot.device_arch)
            if (entry_ids is None or entry.entry_id in entry_ids)
            and entry.supports_cann_version(release)
            and (not entry.optional_provider_pkg.present or entry.optional_provider_pkg.value in installed_providers)
        )
        allowed_skus = {snapshot.sku_id.lower()} | equivalent_skus_for_arch(snapshot.device_arch)
        if query.sku_id.lower() not in allowed_skus:
            return self._reject(
                query,
                snapshot,
                f"rejected_sku_mismatch:query={query.sku_id}:arch={snapshot.device_arch}:catalog_sku={snapshot.sku_id}",
            )
        effective_track: StackTrack = track_spec.value.track if track_spec.present else query.pr_track
        m10_err = _check_m10_legality(query)
        if m10_err.present:
            return self._reject(query, snapshot, m10_err.value)

        if not candidates:
            return self._reject(query, snapshot, f"rejected_unprobed:{query.soc_arch}:{query.abi_id}")

        eff_bindings = (
            tuple(manifest_bindings)
            if manifest_bindings
            else (track_spec.value.active_bindings if track_spec.present else ())
        )
        enabled_passes = set(query.enabled_stack_passes)
        for binding in eff_bindings:
            lp_id = binding.lowering_pass_id
            if lp_id:
                enabled_passes.add(lp_id)
        pass_set = frozenset(enabled_passes)

        admitted: list[tuple[ProbedAbiEntry, str]] = []
        rejections: list[tuple[ProbedAbiEntry, str]] = []
        seen_ids: set[str] = set()
        for entry in candidates:
            if entry.entry_id in seen_ids:
                continue
            seen_ids.add(entry.entry_id)
            err, pr_ref = self._evaluate_entry(
                entry, query,
                effective_track=effective_track,
                enabled_passes=pass_set,
                manifest_bindings=eff_bindings,
            )
            if not err.present:
                admitted.append((entry, pr_ref))
            else:
                rejections.append((entry, err.value))

        if len(admitted) > 1:
            ids = ",".join(sorted(item[0].entry_id for item in admitted))
            raise ModelingError(f"abi_registry_ambiguous_match:{query.soc_arch}:{query.abi_id}:{ids}")
        if not admitted:
            def priority(rejection: tuple[ProbedAbiEntry, str]) -> int:
                return next(
                    (prio for prefix, prio in _REJECTION_PREFIX_PRIORITY if rejection[1].startswith(prefix)),
                    0,
                )

            best_entry, best_err = max(rejections, key=priority)
            return self._reject(query, snapshot, best_err, entry=Slot.of(best_entry))

        entry, pr_ref = admitted[0]
        if effective_track == "eager":
            return self._reject(query, snapshot, f"rejected_eager_track:{entry.entry_id}", entry=Slot.of(entry))

        act_dtype, wt_dtype, quant_mode = _query_dtype_summary(query)
        status: AbiVerdictStatus = "admitted_proposed_pr" if entry.upstream_track == "unmerged_pr" else "admitted_shipping"
        return AbiSupportVerdict.create(
            abi_id=query.abi_id,
            status=status,
            available_on_device=True,
            backend_kind=entry.backend_kind,
            device_arch=query.soc_arch,
            stack_or_cann_version=version,
            act_dtype=act_dtype,
            weight_dtype=wt_dtype,
            quant_mode=quant_mode,
            probe_manifest_sha256=snapshot.payload_sha256,
            engine_speedup_verified=engine_speedup_verified,
            query_digest=query.canonical_digest(),
            matched_entry_id=entry.entry_id,
            symbol_or_kernel=entry.symbol_or_kernel,
            pr_track=effective_track,
            proposed_pr_ref=pr_ref,
            source_ref=Slot.of(entry.source_ref),
            upstream_ref=entry.upstream_ref,
            op_plugin_ref=entry.op_plugin_ref,
            cann_check_params_ref=entry.cann_check_params_ref,
            device_kernel_expansion=entry.device_kernel_expansion,
        )


_registry_lock = Lock()
_active_registry: ProbedAbiRegistry | None = None


def _load_active_registry() -> ProbedAbiRegistry:
    """Read or initialize the current revision while holding the registry lock."""
    global _active_registry
    if _active_registry is None:
        _active_registry = ProbedAbiRegistry.from_directory()
    return _active_registry


def default_abi_registry() -> ProbedAbiRegistry:
    """Return one immutable revision of the live registry."""
    with _registry_lock:
        return _load_active_registry()


def registered_soc_archs() -> tuple[str, ...]:
    """List architecture labels in deterministic order for the live revision."""
    return tuple(sorted(default_abi_registry().archs))


def abi_registry_version() -> int:
    """Return the process-local revision, advanced by every successful mutation."""
    return default_abi_registry().version


def _update_registry(arch: str, snapshot: Slot[AbiCatalogSnapshot], *, require_existing: bool) -> int:
    global _active_registry
    arch = _norm_arch(arch)
    with _registry_lock:
        current = _load_active_registry()
        if require_existing and arch not in current.archs:
            raise ModelingError(f"abi_registry_arch_not_loaded:{arch}")
        if not require_existing and arch in current.archs:
            raise ModelingError(f"abi_registry_arch_already_registered:{arch}")

        catalogs = dict(current._snapshots)
        in_process_archs = current._in_process_archs
        if snapshot.present:
            catalog = snapshot.value
            catalog.verify_seal(catalog.payload_sha256)
            catalogs[arch] = AbiCatalogSnapshot.create(
                catalog.device_arch, catalog.sku_id, catalog.stack_or_cann_version,
                catalog.entries, catalog.schema_version, catalog.payload_sha256,
            )
            in_process_archs |= {arch}
        else:
            del catalogs[arch]
            in_process_archs -= {arch}

        revision = ProbedAbiRegistry(
            catalogs, version=current.version + 1, in_process_archs=in_process_archs,
        )
        _active_registry = revision
        return revision.version


def register_abi_snapshot(snapshot: AbiCatalogSnapshot) -> int:
    """Register a sealed catalog with a canonical architecture label and return the revision."""
    return _update_registry(snapshot.device_arch, Slot.of(snapshot), require_existing=False)


def replace_abi_snapshot(snapshot: AbiCatalogSnapshot) -> int:
    """Replace a registered architecture's catalog and return the new revision."""
    return _update_registry(snapshot.device_arch, Slot.of(snapshot), require_existing=True)


def unregister_abi_snapshot(device_arch: str) -> int:
    """Remove an architecture from live lookup and return the new revision."""
    return _update_registry(device_arch, EMPTY_SLOT, require_existing=True)


def shipping_abi_symbols(snapshot: AbiCatalogSnapshot) -> frozenset[str]:
    """Project the exact entry points of merged, device-available ABI rows."""
    return frozenset(
        entry.symbol_or_kernel for entry in snapshot.entries
        if entry.available_on_device and entry.upstream_track == "merged"
    )


__all__ = [
    "SOC_ARCHS",
    "OperatorAbiValidator",
    "ProbedAbiRegistry",
    "RegisteredAbiValidator",
    "VersionedAbiSnapshot",
    "abi_registry_version",
    "default_abi_dir",
    "default_abi_registry",
    "default_sku_for_arch",
    "dispatch_operator_abi_validators",
    "equivalent_skus_for_arch",
    "load_abi_snapshots",
    "parse_abi_snapshot",
    "parse_cann_version",
    "pinned_abi_version",
    "register_abi_snapshot",
    "register_abi_validator",
    "registered_abi_validators",
    "registered_soc_archs",
    "replace_abi_snapshot",
    "shipping_abi_symbols",
    "unregister_abi_snapshot",
]
