# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Audit ordered Stage E device launches against profiler CSV occurrences.

The JSON manifest has a ``cases`` array. Each case supplies ``case_id``,
``family``, ``model``, ``hardware``, ``options`` for compose_case and ``step``
for StepRequest. ``stack_pin`` selects a canonical Stage E stack and CANN
release. Positive cases supply ``captures`` mapping decimal physical
rank IDs to CSV paths relative to the manifest. A CSV must contain exactly
the profiler rows for the model step and rank under audit. Negative golden
probes supply ``expected_error`` with the literal diagnostic to require.

For milestone audits the manifest must also declare its ``required_families``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, TypedDict

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

_TIER_ONE_FAMILY_COUNT = 7
_NEGATIVE_GOLDEN_COUNT = 33
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


class Launch(NamedTuple):
    symbol: str
    stream: str | None = None
    input_shapes: tuple[str, ...] | None = None
    input_dtypes: tuple[str, ...] | None = None
    output_shapes: tuple[str, ...] | None = None
    output_dtypes: tuple[str, ...] | None = None
    duration_us: float | None = None
    parent: int | None = None
    abi: str | None = None
    capture_mode: str | None = None


class Divergence(TypedDict):
    idx: int
    sil_op: str | None
    sim_op: str | None
    sil_shapes: tuple[tuple[str, ...] | None, tuple[str, ...] | None] | None
    sim_shapes: tuple[tuple[str, ...] | None, tuple[str, ...] | None] | None
    differing_fields: list[str]
    silicon: dict[str, object] | None
    simulator: dict[str, object] | None


class LaunchComparison(TypedDict):
    predicted_launches: int
    observed_launches: int
    matched_launches: int
    lcs_length: int
    lcs_over_silicon: float | None
    lcs_over_simulator: float | None
    lcs_ratio: float
    missing: dict[str, int]
    unexpected: dict[str, int]
    missing_duration_us: float
    phantom_duration_us: float
    missing_launches_without_duration: int
    phantom_launches_without_duration: int
    unshared_signature_fields: dict[str, int]
    stream_pairs_compared: int
    stream_topology_matches: bool | None
    first_divergence: Divergence | None
    passed: bool
    exact_ordered_match: bool


_SIGNATURE_FIELDS = ("input_shapes", "input_dtypes", "output_shapes", "output_dtypes")
_TILELANG_MQSMLA_SYMBOL = re.compile(r"_Z[1-9]\d*kernel_MqsmlaKernel___call__[A-Za-z0-9_]*")
_DTYPE_ALIASES = {
    "float": "fp32", "float32": "fp32", "half": "fp16", "float16": "fp16",
    "double": "fp64", "float64": "fp64", "bfloat16": "bf16",
    "float8_e4m3fn": "fp8_e4m3", "float8_e8m0": "fp8_e8m0",
    "float8_e5m2": "fp8_e5m2", "float4_e2m1": "fp4_e2m1",
}


def _dtype(value: str) -> str:
    name = value.strip().lower().removeprefix("dt_")
    alias = _DTYPE_ALIASES.get(name)
    return name if alias is None else alias


def _signature(value: str | None, *, dtype: bool = False) -> tuple[str, ...] | None:
    if value is None or value.strip() in {"", "N/A", '""'}:
        return None
    fields = value.strip().removeprefix('"').removesuffix('"').split(";")
    return tuple(_dtype(field) if dtype else "".join(field.split()) for field in fields)


def canonicalize_symbol(symbol: str) -> str:
    """Canonicalize Itanium-mangled TileLang MqsmlaKernel device symbols."""
    if _TILELANG_MQSMLA_SYMBOL.fullmatch(symbol.strip()):
        return "MqsmlaKernel"
    return symbol


def _normalize_launch(row: Launch | str) -> Launch:
    if isinstance(row, str):
        return Launch(canonicalize_symbol(row))
    symbol = canonicalize_symbol(row.symbol)
    return row if symbol == row.symbol else row._replace(symbol=symbol)


def observed_launch(
    symbol: str, stream: str | None, in_shapes: str | None, in_dtypes: str | None,
    out_shapes: str | None, out_dtypes: str | None, duration_us: float | None,
) -> Launch:
    if not symbol.strip():
        raise ValueError("missing device Type")
    return Launch(
        canonicalize_symbol(symbol), stream if stream not in {"", "N/A"} else None,
        _signature(in_shapes), _signature(in_dtypes, dtype=True),
        _signature(out_shapes), _signature(out_dtypes, dtype=True), duration_us,
    )


def read_device_types(path: Path) -> tuple[Launch, ...]:
    """Read one rank's capture in CSV row order, including graph and helper launches."""
    observed: list[Launch] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or rows.fieldnames.count("Type") != 1:
            raise ValueError(f"{path}: expected exactly one CSV Type column")
        for row in rows:
            duration = row.get("Duration(us)")
            try:
                observed.append(observed_launch(
                    row["Type"], row.get("Stream ID"), row.get("Input Shapes"), row.get("Input Data Types"),
                    row.get("Output Shapes"), row.get("Output Data Types"),
                    float(duration) if duration not in {None, "", "N/A"} else None,
                ))
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{rows.line_num}: {exc}") from exc
    if not observed:
        raise ValueError(f"{path}: empty capture")
    return tuple(observed)


def _ports(
    contracts: tuple[TensorPortContract, ...], layouts: tuple[PhysicalTensorLayout, ...],
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    ports = contracts or layouts
    if not ports:
        return None, None
    return (
        tuple(",".join(map(str, port.physical_shape)) for port in ports),
        tuple(_dtype(port.dtype) for port in ports),
    )


def _expand(kernel: PhysicalKernelOp, ordinal: int, duration_us: float) -> tuple[Launch, ...]:
    abi: ResolvedAbiCapability = kernel.abi_binding
    symbols = abi.device_kernel_expansion
    if len(symbols) == 1:
        in_shapes, in_dtypes = _ports(kernel.input_ports, kernel.inputs)
        out_shapes, out_dtypes = _ports(kernel.output_ports, kernel.outputs)
    else:
        in_shapes = in_dtypes = out_shapes = out_dtypes = None
    return tuple(
        Launch(symbol, str(kernel.stream_id), in_shapes, in_dtypes, out_shapes, out_dtypes,
               duration_us, ordinal, abi.aclnn_symbol, kernel.capture_mode)
        for symbol in symbols
    )


def plan_launches(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, rank: int) -> tuple[Launch, ...]:
    """Expand ABI symbols in evaluated receipt order using the sealed rank's physical ops."""
    for plan_rank, kernels in plan.kernels_by_rank:
        if plan_rank == rank:
            physical = {kernel.occurrence_key: kernel for kernel in kernels}
            return tuple(
                launch for ordinal, row in enumerate(receipt.kernels) if row.occurrence_key in physical
                for launch in _expand(physical[row.occurrence_key], ordinal, row.duration_us)
            )
    raise ModelingError(f"device_kernel_launch_rank_missing:{rank}")


def _same(sim: Launch, sil: Launch) -> bool:
    return sim.symbol == sil.symbol and all(
        left is None or right is None or left == right
        for left, right in zip(sim[2:6], sil[2:6], strict=True)
    )


def _lcs(sim: tuple[Launch, ...], sil: tuple[Launch, ...], prefix: int) -> list[tuple[int, int]]:
    """Reconstruct one LCS with a sparse patience search over equal-symbol candidates."""
    by_symbol: dict[str, list[int]] = {}
    for index in range(prefix, len(sim)):
        by_symbol.setdefault(sim[index].symbol, []).append(index)
    ends: list[int] = []
    links: list[tuple[int, int, int]] = []
    tails: list[int] = []
    for sil_idx in range(prefix, len(sil)):
        for sim_idx in reversed(by_symbol.get(sil[sil_idx].symbol) or ()):
            if not _same(sim[sim_idx], sil[sil_idx]):
                continue
            depth = bisect_left(ends, sim_idx)
            if depth < len(ends) and ends[depth] == sim_idx:
                continue
            previous = tails[depth - 1] if depth else -1
            link = len(links)
            links.append((sim_idx, sil_idx, previous))
            if depth == len(ends):
                ends.append(sim_idx)
                tails.append(link)
            else:
                ends[depth] = sim_idx
                tails[depth] = link
    matched: list[tuple[int, int]] = []
    link = tails[-1] if tails else -1
    while link != -1:
        sim_idx, sil_idx, link = links[link]
        matched.append((sim_idx, sil_idx))
    return [(index, index) for index in range(prefix)] + matched[::-1]


def _unmatched(launches: tuple[Launch, ...], matched: set[int]) -> tuple[dict[str, int], float, int]:
    counts: dict[str, int] = {}
    parents = {launches[index].parent for index in matched}
    charged: set[int] = set()
    duration = 0.0
    unknown = 0
    for index, launch in enumerate(launches):
        if index in matched:
            continue
        counts[launch.symbol] = counts.setdefault(launch.symbol, 0) + 1
        if launch.duration_us is None or (launch.parent is not None and launch.parent in parents):
            unknown += 1
        elif launch.parent not in charged:
            duration += launch.duration_us
            if launch.parent is not None:
                charged.add(launch.parent)
    return counts, duration, unknown


def compare_launches(predicted: Sequence[Launch | str], observed: Sequence[Launch | str]) -> LaunchComparison:
    if not isinstance(predicted, Sequence) or not isinstance(observed, Sequence) or isinstance(
        predicted, (str, bytes)
    ) or isinstance(observed, (str, bytes)):
        raise TypeError("ordered launch sequences required")
    sim, sil = (tuple(_normalize_launch(row) for row in rows) for rows in (predicted, observed))
    prefix = next(
        (idx for idx, pair in enumerate(zip(sim, sil, strict=False)) if not _same(*pair)),
        min(len(sim), len(sil)),
    )
    passed = prefix == len(sim) == len(sil)
    pairs = _lcs(sim, sil, prefix)
    lcs = len(pairs)
    missing, missing_us, missing_unknown = _unmatched(sil, {sil_idx for _, sil_idx in pairs})
    phantom, phantom_us, phantom_unknown = _unmatched(sim, {sim_idx for sim_idx, _ in pairs})
    unshared: dict[str, int] = {}
    stream_pairs: set[tuple[str, str]] = set()
    stream_pairs_compared = 0
    for sim_idx, sil_idx in pairs:
        sim_row, sil_row = sim[sim_idx], sil[sil_idx]
        if sim_row.stream is not None and sil_row.stream is not None:
            stream_pairs.add((sim_row.stream, sil_row.stream))
            stream_pairs_compared += 1
        for field, left, right in zip(_SIGNATURE_FIELDS, sim_row[2:6], sil_row[2:6], strict=True):
            if (left is None) != (right is None):
                unshared[field] = unshared.setdefault(field, 0) + 1
    divergent: Divergence | None = None
    if not passed:
        sim_row = sim[prefix] if prefix < len(sim) else None
        sil_row = sil[prefix] if prefix < len(sil) else None
        fields = ["occurrence"]
        if sim_row is not None and sil_row is not None:
            fields = [
                field for field, left, right in zip(
                    ("symbol", *_SIGNATURE_FIELDS),
                    (sim_row.symbol, *sim_row[2:6]),
                    (sil_row.symbol, *sil_row[2:6]),
                    strict=True,
                )
                if left is not None and right is not None and left != right
            ]
        divergent = {
            "idx": prefix,
            "sil_op": sil_row.symbol if sil_row else None, "sim_op": sim_row.symbol if sim_row else None,
            "sil_shapes": (sil_row.input_shapes, sil_row.output_shapes) if sil_row else None,
            "sim_shapes": (sim_row.input_shapes, sim_row.output_shapes) if sim_row else None,
            "differing_fields": fields, "silicon": sil_row._asdict() if sil_row else None,
            "simulator": sim_row._asdict() if sim_row else None,
        }
    return {
        "predicted_launches": len(sim), "observed_launches": len(sil), "matched_launches": lcs,
        "lcs_length": lcs, "lcs_over_silicon": lcs / len(sil) if sil else None,
        "lcs_over_simulator": lcs / len(sim) if sim else None,
        "lcs_ratio": lcs / max(len(sim), len(sil)) if sim or sil else 1.0,
        "missing": missing, "unexpected": phantom, "missing_duration_us": missing_us,
        "phantom_duration_us": phantom_us, "missing_launches_without_duration": missing_unknown,
        "phantom_launches_without_duration": phantom_unknown, "unshared_signature_fields": unshared,
        "stream_pairs_compared": stream_pairs_compared,
        "stream_topology_matches": (
            len(stream_pairs) == len({sim_stream for sim_stream, _ in stream_pairs})
            == len({sil_stream for _, sil_stream in stream_pairs}) if stream_pairs else None
        ),
        "first_divergence": divergent, "passed": passed, "exact_ordered_match": passed,
    }


def reject_prediction_overrides(value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("predicted_"):
                raise ValueError(f"caller-supplied prediction is forbidden: {key}")
            reject_prediction_overrides(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_prediction_overrides(item)


def _audit_case(entry: dict, root: Path) -> dict:
    reject_prediction_overrides(entry)
    expected_error = entry.get("expected_error")
    result = {"case_id": entry["case_id"], "family": entry["family"], "negative": expected_error is not None}
    if entry["hardware"] not in STAGE_E_ACTIVE_SKUS:
        raise ValueError(f"{entry['case_id']}: expected a canonical Stage E hardware SKU")
    options = {**entry["options"], "admission_mode": _PROBE}
    step = dict(entry["step"])
    if isinstance(step.get("sequences"), list):
        step["sequences"] = tuple(step["sequences"])
    request = StepRequest(**{**step, "admission_mode": _PROBE})
    pin = StackReleasePin(entry["stack_pin"]) if "stack_pin" in entry else None
    version = STAGE_E_OFFICIAL_TRACK_PINS[pin] if pin is not None else None
    try:
        case = compose_case(entry["model"], entry["hardware"], options=options)
        if pin is not None and version is not None:
            case = replace(case, runtime=replace(
                case.runtime, stack_version=pin.value,
                metadata=(*case.runtime.metadata, ("cann_version", version)),
            ))
            providers = case.runtime.environment_declaration.installed_providers
            snapshot = load_cann_abi_snapshot(case.machine.arch_family, version, installed_providers=providers)
            spine = CanonicalOriginSpine(case, abi_snapshot=Slot.of(snapshot))
        else:
            spine = CanonicalOriginSpine(case)
        invocation = spine.resolve_invocation(request)
        plan = spine.compile_physical_plan(invocation.program, invocation)
        plan.validate_executable_abis()
        receipt = spine.evaluate(plan, request.scope)
    except ModelingError as exc:
        diagnostic = str(exc)
        return {**result, "passed": bool(expected_error and expected_error in diagnostic), "diagnostic": diagnostic}
    if expected_error is not None:
        return {**result, "passed": False, "diagnostic": "expected rejection, compiled an executable plan"}
    ranks = {
        rank: compare_launches(plan_launches(plan, receipt, int(rank)), read_device_types(root / path))
        for rank, path in entry["captures"].items()
    }
    return {**result, "ranks": ranks, "passed": all(row["passed"] for row in ranks.values())}


def _validate_manifest(manifest: dict) -> None:
    reject_prediction_overrides(manifest)
    cases = manifest["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest requires a nonempty cases array")
    ids = set()
    for entry in cases:
        for key in ("case_id", "family", "model", "hardware"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ValueError(f"case {key} must be nonempty text")
        case_id = entry["case_id"]
        if case_id in ids:
            raise ValueError(f"duplicate case_id: {case_id}")
        ids.add(case_id)
        if not isinstance(entry["options"], dict) or not isinstance(entry["step"], dict):
            raise ValueError(f"{case_id}: options and step must be objects")
        if "expected_error" in entry:
            if "captures" in entry or not isinstance(entry["expected_error"], str) or not entry["expected_error"].strip():
                raise ValueError(f"{case_id}: negative probes require a nonempty expected_error")
        else:
            captures = entry["captures"]
            if not isinstance(captures, dict) or not captures or any(
                not rank.isascii() or not rank.isdecimal() or str(int(rank)) != rank
                or not isinstance(path, str) or not path.strip() for rank, path in captures.items()
            ):
                raise ValueError(f"{case_id}: captures must map canonical rank IDs to CSV paths")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--require-milestone", action="store_true", help="require seven families and 33 negative probes")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        _validate_manifest(manifest)
        rows = [_audit_case(entry, args.manifest.parent) for entry in manifest["cases"]]
        families = {row["family"] for row in rows if not row["negative"]}
        negatives = sum(row["negative"] for row in rows)
        required = manifest.get("required_families")
        if "required_families" in manifest and (
            not isinstance(required, list) or any(not isinstance(family, str) or not family.strip() for family in required)
        ):
            raise ValueError("required_families must be an array of family names")
        milestone_covered = (
            isinstance(required, list)
            and len(required) == len(set(required)) == _TIER_ONE_FAMILY_COUNT
            and set(required) == families
            and negatives == _NEGATIVE_GOLDEN_COUNT
            and all("stack_pin" in entry for entry in manifest["cases"])
        )
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    passed = all(row["passed"] for row in rows) and (milestone_covered or not args.require_milestone)
    print(json.dumps({
        "passed": passed, "milestone_covered": milestone_covered, "families": sorted(families),
        "negative_probes": negatives, "cases": rows,
    }, sort_keys=True, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
