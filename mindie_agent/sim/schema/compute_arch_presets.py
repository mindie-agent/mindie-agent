# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Registered compute-architecture capability presets.

[Role]
  Declare payload roles, native compute modes, casts and directional paths.
[Invariants]
  Preset data records structural capabilities with source provenance.
  A payload format alone does not declare a native compute mode.
[Timeouts & Locks]
  Static preset construction. No I/O or locks.
[Side-Effect Policy]
  Builds capability mappings without loading devices or captures.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, TypedDict

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

from .compute_peak_aliases import canonical_format
from .device_input import SubtileWaveSpec


class _RepresentationRoles(Protocol):
    @property
    def roles(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class DataPath:
    """A directional route with representation, owner reach, buffer and sync.

    ``unit`` names the transfer resource when the source declares one. It stays
    empty when the route's existence is sourced but its service role is not:
    the path is still queryable and never invents a rate.
    """

    name: str
    source: str
    target: str
    roles: tuple[str, ...]
    unit: str = ""
    executor: str = ""
    reach: tuple[str, ...] = field(default_factory=tuple)
    buffer: str = ""
    sync: str = "pipe"
    alignment_bytes: int = 1
    representations: tuple[str, ...] = ()
    provenance: JsonValue = field(default_factory=dict)

    @property
    def direction(self) -> str:
        return f"{self.source}->{self.target}"

    def supports(self, representation: str,
                 registry: Mapping[str, _RepresentationRoles]) -> bool:
        name = canonical_format(representation)
        if self.representations and name not in self.representations:
            return False
        declared = registry.get(name) or registry.get(representation)
        if declared is None:
            return False
        return bool(set(self.roles) & set(declared.roles))

    def to_dict(self) -> JsonObject:
        return {"source": self.source, "target": self.target,
                "roles": list(self.roles),
                **({"unit": self.unit} if self.unit else {}),
                **({"executor": self.executor} if self.executor else {}),
                **({"reach": list(self.reach)} if self.reach else {}),
                **({"buffer": self.buffer} if self.buffer else {}),
                "sync": self.sync, "alignment_bytes": self.alignment_bytes,
                **({"representations": list(self.representations)}
                   if self.representations else {}),
                "provenance": self.provenance}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alignment_bytes": encode(self.alignment_bytes),
            "buffer": encode(self.buffer),
            "executor": encode(self.executor),
            "name": encode(self.name),
            "provenance": encode(self.provenance),
            "reach": encode(self.reach),
            "representations": encode(self.representations),
            "roles": encode(self.roles),
            "source": encode(self.source),
            "sync": encode(self.sync),
            "target": encode(self.target),
            "unit": encode(self.unit),
        }

_NIBBLE_FORMAT_BITS = 4
_BYTE_BITS = 8
_HALFWORD_FORMAT_BITS = 16
_WORD_FORMAT_BITS = 32
_CUBE_DIM = 16
_NIBBLE_CUBE_K = 64
_BYTE_CUBE_K = 32
_HF32_CUBE_K = 8
_DAV_2201_FP32_CUBE_K = 4
_DAV_3510_FP32_CUBE_K = 1
_BIAS_FIXPIPE_BYTES_PER_CYCLE = 32
_DAV_3510_UB_COPY_BYTES_PER_CYCLE = 256

_DIRECT_ROUTE_ALIGNMENT = {
    "gm": 1, "l1": 32, "l0a": 512, "l0b": 512, "l0c": 64, "ub": 32,
    "bt": 32, "fb": 64,
}


def _prov(kind: str, architecture: str, basis: str, source: str) -> JsonObject:
    return {"kind": kind, "architecture": architecture, "basis": basis,
            "source": source}


_2201_SOURCE = "registered A2/A3 profile npu_arch=2201 and design 4.7"
_3510_SOURCE = ("data/observations/sources/arch3510-physical-services/"
                "platform-units/npu_arch_3510.md")


def _storage_representations(
    architecture: str, source: str, *, fp8_operand: bool, int4_operand: bool,
) -> JsonObject:
    """Payload formats every family stores/transfers; operand roles differ."""
    result: JsonObject = {}
    for name, bits, roles in (
        ("bf16", _HALFWORD_FORMAT_BITS, ("storage", "transfer", "operand", "accumulator")),
        ("fp16", _HALFWORD_FORMAT_BITS, ("storage", "transfer", "operand", "accumulator")),
        ("fp32", _WORD_FORMAT_BITS, ("storage", "transfer", "operand", "accumulator")),
        ("hf32", _WORD_FORMAT_BITS, ("storage", "transfer", "operand")),
        ("int8", _BYTE_BITS, ("storage", "transfer", "operand")),
        ("int4", _NIBBLE_FORMAT_BITS, (("storage", "transfer", "operand") if int4_operand
                     else ("storage", "transfer"))),
        ("int32", _WORD_FORMAT_BITS, ("storage", "transfer", "accumulator")),
        ("u8", _BYTE_BITS, ("storage", "transfer")),
        ("s8", _BYTE_BITS, ("storage", "transfer")),
        ("u16", _HALFWORD_FORMAT_BITS, ("storage", "transfer")),
        ("s16", _HALFWORD_FORMAT_BITS, ("storage", "transfer")),
        ("u32", _WORD_FORMAT_BITS, ("storage", "transfer")),
        ("s32", _WORD_FORMAT_BITS, ("storage", "transfer")),
    ):
        result[name] = {"bits": bits, "roles": list(roles),
                        "alignment_bytes": max(1, bits // _BYTE_BITS),
                        "provenance": _prov("payload_format", architecture,
                                            "payload storage/transfer role", source)}
    fp8_roles = ("storage", "transfer", "operand") if fp8_operand else (
        "storage", "transfer")
    for name in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        result[name] = {"bits": _BYTE_BITS, "roles": list(fp8_roles), "alignment_bytes": 1,
                        "provenance": _prov(
                            "payload_format", architecture,
                            ("8-bit payload may be stored/transferred; native FP8 "
                             "matrix is a separate declared mode")
                            if not fp8_operand else "native FP8 operand",
                            source)}
    if fp8_operand:
        for name, bits in (("fp4_e2m1", _NIBBLE_FORMAT_BITS), ("mxfp4", _NIBBLE_FORMAT_BITS),
                           ("hifloat8", _BYTE_BITS), ("mxfp8", _BYTE_BITS)):
            result[name] = {
                "bits": bits, "roles": list(fp8_roles), "alignment_bytes": 1,
                "provenance": _prov("payload_format", architecture, "native Cube operand", source),
            }
    return result


def _native_machine_modes(architecture: str, source: str, *, fp8: bool, int4_operand: bool) -> JsonObject:
    modes: JsonObject = {}
    formats = [
        ("bf16", "fp32"), ("fp16", "fp32"), ("fp32", "fp32"),
        ("hf32", "fp32"), ("int8", "int32"),
    ]
    if int4_operand:
        # arch2201 converts INT4 k64; arch3510 storage-only INT4 (S4 is not a
        # native Cube operand) must not become a Cube mode through a peak.
        formats.append(("int4", "int32"))
    if fp8:
        formats.extend((operand, "fp32") for operand in ("fp4_e2m1", "mxfp4", "hifloat8", "mxfp8"))
    for operand, accumulator in formats:
        name = f"{operand}_x_{operand}_acc_{accumulator}"
        modes[name] = {"kind": "matrix", "operands": [operand],
                       "accumulators": [accumulator], "unit": "cube",
                       "provenance": _prov("native_matrix_mode", architecture,
                                           "native matrix operand/accumulator",
                                           source)}
    if fp8:
        for operand in ("fp8_e4m3", "fp8_e5m2"):
            name = f"{operand}_x_{operand}_acc_fp32"
            modes[name] = {"kind": "matrix",
                           "operands": [operand, "fp8"],
                           "accumulators": ["fp32"], "unit": "cube",
                           "provenance": _prov(
                               "native_matrix_mode", architecture,
                               "native FP8 matrix operand; FP32 accumulator is "
                               "the declared profile condition (source lists "
                               "operand formats only)", source)}
    return modes


def _casts(
    architecture: str, source_ref: str, extra: tuple[tuple[str, str, bool], ...] = (),
) -> JsonObject:
    return {
        f"{source_format}->{target}": {
            "source": source_format, "target": target,
            "lossless": lossless,
            "provenance": _prov(
                "declared_element_conversion", architecture,
                "representation conversion only; no selected kernel, runtime "
                "implementation or rate is claimed", source_ref)}
        for source_format, target, lossless in (
            ("bf16", "fp32", True), ("fp32", "bf16", False),
            ("fp16", "fp32", True), ("fp32", "fp16", False),
            ("bf16", "fp16", False), ("fp16", "bf16", False),
            ("hf32", "fp32", True), ("fp32", "hf32", False), *extra,
        )
    }


def _path(
    source: str, target: str, roles: tuple[str, ...], *, unit: str, executor: str,
    reach: Sequence[str], buffer: str, representation_provenance: JsonObject, sync: str = "pipe",
) -> DataPath:
    source_alignment = _DIRECT_ROUTE_ALIGNMENT[source]
    target_alignment = _DIRECT_ROUTE_ALIGNMENT[target]
    provenance: JsonObject = {
        **representation_provenance,
        "source_alignment_bytes": source_alignment, "target_alignment_bytes": target_alignment,
    }
    return DataPath(
        f"{source}->{target}", source, target, roles, unit, executor, tuple(reach), buffer, sync,
        max(source_alignment, target_alignment), provenance=provenance,
    )


def _paths_2201() -> JsonObject:
    source = _prov("directional_data_path", "npu_arch_2201",
                   "registration of the legacy direct-route set", _2201_SOURCE)
    paths: JsonObject = {}
    for name, src, dst, roles, unit, executor, reach, buffer in (
        ("gm->l1", "gm", "l1", ("storage", "transfer"),
         "mte2_aic", "aic", ("aic",), "l1"),
        ("gm->ub", "gm", "ub", ("storage", "transfer"),
         "mte2_aiv", "aiv", ("aiv",), "ub"),
        ("ub->gm", "ub", "gm", ("storage", "transfer"),
         "mte3", "aiv", ("aiv",), ""),
        ("l1->l0a", "l1", "l0a", ("operand",), "mte1", "aic", ("aic",), "l0a"),
        ("l1->l0b", "l1", "l0b", ("operand",), "mte1", "aic", ("aic",), "l0b"),
        ("l0c->gm", "l0c", "gm", ("accumulator",),
         "fixpipe", "aic", ("aic",), ""),
        ("l0c->l1", "l0c", "l1", ("accumulator",),
         "fixpipe", "aic", ("aic",), "l1"),
        # 2201 expresses C/V exchange through GM; these direct routes exist.
        ("gm->l0a", "gm", "l0a", ("operand",),
         "mte2_aic", "aic", ("aic",), "l0a"),
        ("gm->l0b", "gm", "l0b", ("operand",),
         "mte2_aic", "aic", ("aic",), "l0b"),
        ("l1->gm", "l1", "gm", ("storage", "transfer"), "mte3", "aic", ("aic",), ""),
    ):
        paths[name] = _path(src, dst, roles, unit=unit, executor=executor,
                            reach=reach, buffer=buffer,
                            representation_provenance=source).to_dict()
    return paths


def _paths_3510() -> JsonObject:
    source = _prov("directional_data_path", "npu_arch_3510",
                   "sourced L0C->UB and UB->L1 additions; GM->L0A/L0B and "
                   "L1->GM removed", _3510_SOURCE)
    paths: JsonObject = {}
    for name, src, dst, roles, unit, executor, reach, buffer, sync in (
        ("gm->l1", "gm", "l1", ("storage", "transfer"),
         "mte2_aic", "aic", ("aic",), "l1", "pipe"),
        ("gm->ub", "gm", "ub", ("storage", "transfer"),
         "mte2_aiv", "aiv", ("aiv",), "ub", "pipe"),
        ("ub->gm", "ub", "gm", ("storage", "transfer"),
         "mte3", "aiv", ("aiv",), "", "pipe"),
        ("l1->l0a", "l1", "l0a", ("operand",),
         "mte1", "aic", ("aic",), "l0a", "pipe"),
        ("l1->l0b", "l1", "l0b", ("operand",),
         "mte1", "aic", ("aic",), "l0b", "pipe"),
        # Sourced L1->UB route; the profile binds the shared MTE1 mode at
        # 128 B/cycle. T07 confirms the final owner/sync/capacity contract.
        ("l1->ub", "l1", "ub", ("storage", "transfer"),
         "mte1_l1_ub", "aic", ("aic", "aiv"), "ub", "event"),
        ("l0c->gm", "l0c", "gm", ("accumulator",),
         "fixpipe", "aic", ("aic",), "", "pipe"),
        ("l0c->l1", "l0c", "l1", ("accumulator",),
         "fixpipe", "aic", ("aic",), "l1", "pipe"),
        ("l0c->ub", "l0c", "ub", ("accumulator",),
         "fixpipe", "aic", ("aic", "aiv"), "ub", "event"),
        ("ub->l1", "ub", "l1", ("storage", "transfer"),
         "mte3", "aiv", ("aic", "aiv"), "l1", "event"),
    ):
        provenance = source
        if name == "l1->ub":
            provenance = {
                **source,
                "basis": ("sourced L1->UB PIPE_MTE1 128 B/cycle route; profile binds shared "
                          "MTE1 mode mte1_l1_ub; final owner/sync/capacity remains T07"),
            }
        paths[name] = _path(
            src, dst, roles, unit=unit, executor=executor, reach=reach,
            buffer=buffer, sync=sync, representation_provenance=provenance,
        ).to_dict()
    return paths


def _local_copy_paths(architecture: str, source: str, *, ub_rate: Slot[int]) -> dict[str, DataPath]:
    # The compute-arch interchange schema describes movement between distinct
    # storage domains. Datapath adds local copies and the dedicated BT/FB ports.
    paths: dict[str, DataPath] = {}
    bias_rate = Slot.of(_BIAS_FIXPIPE_BYTES_PER_CYCLE)
    for src, dst, unit, executor, pipe, rate in (
        ("ub", "ub", "ub_copy" if ub_rate.present else "vector", "aiv", "PIPE_V", ub_rate),
        ("l1", "bt", "mte1", "aic", "PIPE_MTE1", bias_rate),
        ("l1", "fb", "fixpipe", "aic", "PIPE_FIX", bias_rate),
    ):
        name = f"{src}->{dst}"
        provenance = _prov("directional_data_path", architecture, pipe, source)
        if rate.present:
            provenance["bytes_per_cycle"] = rate.value
        paths[name] = _path(src, dst, ("storage", "transfer"), unit=unit,
                            executor=executor, reach=(executor,), buffer=dst,
                            representation_provenance=provenance)
    return paths


def _subtile_waves(*, fp32_cube_k: int, extra: Mapping[str, int]) -> tuple[SubtileWaveSpec, ...]:
    sizes = {"bf16": _CUBE_DIM, "fp16": _CUBE_DIM, "int8": _BYTE_CUBE_K,
             "hf32": _HF32_CUBE_K, **extra}
    sizes["fp32"] = _HF32_CUBE_K
    return tuple(
        SubtileWaveSpec(
            native_mode=mode, tile_m=_CUBE_DIM, tile_n=_CUBE_DIM, tile_k=tile_k,
            independently_issuable_m=_CUBE_DIM, owner_groups=1,
            cube_k=Slot.of(fp32_cube_k if mode == "fp32" else tile_k),
        )
        for mode, tile_k in sizes.items()
    )


class _CapabilityPreset(TypedDict):
    representations: JsonObject
    native_compute: JsonObject
    casts: JsonObject
    paths: JsonObject
    local_copy_paths: dict[str, DataPath]
    subtile_waves: tuple[SubtileWaveSpec, ...]


CAPABILITY_PRESETS: dict[str, _CapabilityPreset] = {
    "npu_arch_2201": {
        "representations": _storage_representations(
            "npu_arch_2201", _2201_SOURCE, fp8_operand=False,
            int4_operand=True),
        "native_compute": _native_machine_modes(
            "npu_arch_2201", _2201_SOURCE, fp8=False, int4_operand=True),
        "casts": _casts("npu_arch_2201", _2201_SOURCE),
        "paths": _paths_2201(),
        "local_copy_paths": _local_copy_paths("npu_arch_2201", _2201_SOURCE, ub_rate=EMPTY_SLOT),
        "subtile_waves": _subtile_waves(fp32_cube_k=_DAV_2201_FP32_CUBE_K, extra={"int4": _NIBBLE_CUBE_K}),
    },
    "npu_arch_3510": {
        "representations": _storage_representations(
            "npu_arch_3510", _3510_SOURCE, fp8_operand=True,
            int4_operand=False),
        "native_compute": _native_machine_modes(
            "npu_arch_3510", _3510_SOURCE, fp8=True, int4_operand=False),
        "casts": _casts("npu_arch_3510", _3510_SOURCE, extra=(
            ("bf16", "hifloat8", False), ("hifloat8", "bf16", True),
            ("bf16", "fp8_e4m3", False), ("fp8_e4m3", "bf16", True),
            ("bf16", "fp8_e5m2", False), ("fp8_e5m2", "bf16", True),
        )),
        "paths": _paths_3510(),
        "local_copy_paths": _local_copy_paths(
            "npu_arch_3510", _3510_SOURCE, ub_rate=Slot.of(_DAV_3510_UB_COPY_BYTES_PER_CYCLE)),
        "subtile_waves": _subtile_waves(fp32_cube_k=_DAV_3510_FP32_CUBE_K, extra={
            "fp4_e2m1": _NIBBLE_CUBE_K, "mxfp4": _NIBBLE_CUBE_K, "hifloat8": _BYTE_CUBE_K,
            "mxfp8": _BYTE_CUBE_K, "fp8_e4m3": _BYTE_CUBE_K, "fp8_e5m2": _BYTE_CUBE_K,
        }),
    },
}


def preset_datapath_parts(
    preset_name: str, declared_waves: Sequence[SubtileWaveSpec],
) -> tuple[tuple[DataPath, ...], tuple[SubtileWaveSpec, ...]]:
    """Resolve the preset's local paths and fill omitted wave geometry."""
    preset = CAPABILITY_PRESETS.get(preset_name)
    paths = tuple(preset["local_copy_paths"].values()) if preset is not None else ()
    preset_waves = preset["subtile_waves"] if preset is not None else ()
    waves = {wave.native_mode: wave for wave in preset_waves}
    for wave in declared_waves:
        default_wave = waves.get(wave.native_mode)
        if not wave.cube_k.present and default_wave is not None:
            cube_k = default_wave.cube_k
            if cube_k.present and wave.tile_k % cube_k.value == 0:
                wave = replace(wave, cube_k=cube_k)
        waves[wave.native_mode] = wave
    return paths, tuple(waves.values())
