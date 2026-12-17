# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare qualified device-kernel measurements with independent native-call replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import fmean

from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.ir.types import ExecBoundary
from mindie_agent.contracts.reconciliation import error_percent, percentile
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.call_builders import build_native_call, call_costs
from mindie_agent.sim.primitives.loader import verify_calibration_bundle
from mindie_agent.sim.reconciliation.campaign_integrity import normalize_observation_row_us
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    WireFields,
    decode_json_object,
    is_json_object,
    normalize_json,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software

from .bundle import CalibrationBundleInfo, CalibrationFamily

_REGRESSION_MAPE_PCT = 10.0
_REGRESSION_ABSOLUTE_US = 2.0


@dataclass(frozen=True, slots=True)
class ParityPair:
    observed_us: float
    baseline_us: float
    observation_sha256: str
    baseline_receipt_sha256: str
    locator: str

    def evidence(self) -> dict[str, JsonTree]:
        return {
            "observed_us": self.observed_us, "baseline_us": self.baseline_us,
            "signed_residual_us": self.baseline_us - self.observed_us,
            "observation_sha256": self.observation_sha256, "baseline_receipt_sha256": self.baseline_receipt_sha256,
            "observation_locator": self.locator,
        }


def parity_statistics(pairs: Sequence[ParityPair]) -> dict[str, JsonTree]:
    """Use the established joint relative and absolute regression criterion on matched observations."""
    absolute: list[float] = []
    signed: list[float] = []
    for pair in pairs:
        ape, bias = error_percent(pair.baseline_us, pair.observed_us)
        if ape is None or bias is None:
            raise ValueError(f"invalid_parity_sample:{pair.locator}")
        absolute.append(ape)
        signed.append(bias)
    mape = fmean(absolute) if absolute else None
    p90 = percentile(absolute, 0.9) if absolute else None
    peak = max((abs(pair.observed_us - pair.baseline_us) for pair in pairs), default=None)
    return {
        "sample_count": len(pairs),
        "mape_pct": round(mape, 4) if mape is not None else None,
        "p90_ape_pct": round(p90, 4) if p90 is not None else None,
        "signed_bias_pct": round(fmean(signed), 4) if signed else None,
        "max_abs_diff_us": round(peak, 4) if peak is not None else None,
        "regression_flag": (
            mape is not None and peak is not None and mape > _REGRESSION_MAPE_PCT and peak > _REGRESSION_ABSOLUTE_US
        ),
        "paired_evidence": [pair.evidence() for pair in pairs],
    }


class _FamilyAlias(StrEnum):
    GEMM = "gemm"
    GROUPED_GEMM = "grouped_gemm"


class _CallBoundary(StrEnum):
    DEVICE = "device_graph"
    SUBMITTED = "submitted_device_graph"


@dataclass(frozen=True, slots=True)
class _Shard:
    family: str
    artifact: Slot[str]


@dataclass(frozen=True, slots=True)
class _Geometry:
    m: int
    n: int
    k: Slot[int]
    groups: Slot[int]
    dtype: str

    def declaration(self, family: str) -> JsonObject:
        if family == CalibrationFamily.NORM:
            return {"api": symbols.RmsNorm, "tensors": {
                "x": {"shape": [self.m, self.n], "dtype": self.dtype},
                "gamma": {"shape": [self.n], "dtype": self.dtype},
            }}
        if self.k.present:
            if family in {CalibrationFamily.MATMUL, _FamilyAlias.GEMM}:
                return {"api": symbols.Matmul, "m": self.m, "n": self.n, "k": self.k.value, "dtype": self.dtype}
            if family in {CalibrationFamily.GMM, _FamilyAlias.GROUPED_GEMM} and self.groups.present:
                return {
                    "api": symbols.GroupedMatmulV4, "m": self.m, "n": self.n, "k": self.k.value,
                    "groups": self.groups.value, "dtype": self.dtype,
                }
        raise ValueError("calibration_native_call_geometry_unavailable")


def _decode_geometry(row: WireFields) -> _Geometry:
    # A lowercase dimension has priority across all sources. A malformed
    # declaration shadows less specific aliases, just like an explicit zero.
    sources = [row]
    for key in ("shape", "params", "canonical_shapes", "op_attrs"):
        nested = row.declared(key)
        if nested.present and is_json_object(nested.value):
            sources.append(WireFields(nested.value, key))

    def dimension(*aliases: str) -> Slot[int]:
        for name in aliases:
            for source in sources:
                token = source.declared(name)
                if token.present:
                    return Slot.of(token.value) if type(token.value) is int and token.value > 0 else EMPTY_SLOT
        return EMPTY_SLOT

    m, n = dimension("m", "M"), dimension("n", "N")
    dtype = row.declared("dtype")
    if not dtype.present or not dtype.value:
        dtype = row.declared("activation_dtype")
    if not m.present or not n.present or not dtype.present or not isinstance(dtype.value, str):
        raise ValueError("calibration_shape_or_dtype_missing")
    return _Geometry(m.value, n.value, dimension("k", "K"), dimension("groups"), dtype.value)


def _call_geometry(family: str, row: WireFields) -> JsonObject:
    api = row.declared("upstream_abi")
    if not api.present or not api.value:
        api = row.declared("api")
    tensors = row.declared("tensors")
    if api.present and isinstance(api.value, str) and tensors.present and is_json_object(tensors.value):
        attrs = row.declared("attrs")
        return {
            "api": api.value, "tensors": tensors.value,
            "attrs": wire_mapping(attrs.value, "invalid_calibration_attributes") if attrs.present else {},
        }
    return _decode_geometry(row).declaration(family)


def _device_baseline(machine: Hardware, declaration: JsonObject) -> tuple[float, str]:
    call = build_native_call(declaration)
    if len(call.ops) != 1:
        raise ValueError("calibration_requires_one_device_kernel")
    # call_costs consumes only the declared tensors. Supply an inert single-layer container of their width.
    op = call.ops[0]
    width = next((tensor.shape[-1] for tensor in op.logical_outputs if tensor.shape), 0)
    if width <= 0:
        raise ValueError("calibration_missing_tensor_width")
    inputs = Case(
        machine=machine, model=ModelSpec(
            name="standalone", layers=1, hidden_size=width, num_heads=1, head_dim=width,
            intermediate_size=width, vocab_size=width,
        ),
        workload=WorkloadSpec(requests=()), runtime=Software(submission={"device_only": True}),
    )
    result = call_costs(inputs, call.ops, recipes=call.recipes)
    if result["boundary"] != _CallBoundary.DEVICE or result["operator_occurrences"] != 1 or result["duration_ms"] <= 0:
        raise ValueError("calibration_requires_one_device_kernel")
    digest = canonical_sha256({
        "sku": machine.sku, "declaration": declaration, "duration_ms": result["duration_ms"],
        "protocol": project_json(result["protocol"]), "boundary": result["boundary"],
    })
    return result["duration_ms"] * 1000, digest


def _decode_shards(bundle: CalibrationBundleInfo) -> tuple[_Shard, ...]:
    document = bundle["raw_bundle"]
    if "empirical_summary" not in document:
        return ()
    summary = wire_mapping(normalize_json(document["empirical_summary"]), "invalid_calibration_summary")
    families = WireFields(summary, "empirical_summary").declared("l0_families")
    if not families.present:
        return ()
    shards: list[_Shard] = []
    for family, descriptor in sorted(wire_mapping(families.value, "invalid_calibration_families").items()):
        row = WireFields(wire_mapping(descriptor, "invalid_calibration_shard"), family)
        artifact = row.declared("artifact")
        path = Slot.of(artifact.value) if artifact.present and isinstance(artifact.value, str) else EMPTY_SLOT
        shards.append(_Shard(family, path))
    return tuple(shards)


def device_pairs(bundle: CalibrationBundleInfo, sku: str, warnings: list[str]) -> dict[str, list[ParityPair]]:
    """Open only manifest-sealed shards. Incomplete observations remain empirical."""
    shards = _decode_shards(bundle)
    if not shards:
        return {}
    if not bundle["bundle_path"] or not bundle["bundle_sha256"]:
        raise ValueError("calibration_device_shards_require_sealed_bundle")
    verified = verify_calibration_bundle(bundle["bundle_path"])
    if verified.manifest_sha256 != bundle["bundle_sha256"]:
        raise ValueError("calibration_bundle_sha256_mismatch")
    machine = parse_hardware({"backend": "ascend", "sku": sku, "num_devices": 1})
    pairs: dict[str, list[ParityPair]] = {}
    for descriptor in shards:
        family = descriptor.family
        if not descriptor.artifact.present:
            warnings.append(f"calibration_shard_missing:{family}")
            continue
        artifact = descriptor.artifact.value
        shard = verified.read_member(verified.root / artifact, "calibration_curve")
        for index, line in enumerate(shard.decode("utf-8").splitlines(), start=1):
            locator = f"{artifact}:{index}"
            row = WireFields(decode_json_object(line), locator)
            declared = row.declared("op_family")
            if declared.present and declared.value != family:
                raise ValueError(f"calibration_shard_family_mismatch:{family}:{index}")
            observed = normalize_observation_row_us(row.data, expected_boundary=ExecBoundary.DEVICE_KERNEL.value)
            if observed is None:
                continue
            try:
                elapsed, digest = _device_baseline(machine, _call_geometry(family, row))
            except ValueError as exc:
                warnings.append(f"calibration_baseline_receipt_unavailable:{locator}:{exc}")
                continue
            pairs.setdefault(family, []).append(ParityPair(observed, elapsed, canonical_sha256(row.data), digest, locator))
    return pairs
