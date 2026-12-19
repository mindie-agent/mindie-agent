# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Join a predeclared Direct-ELF schedule to loaded bytes, captures and raw device tasks."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TypeVar

from mindie_agent.contracts.elf64 import ElfInfo
from mindie_agent.contracts.jit import (
    PendingDeviceLoad,
    PhysicalSymbolMapping,
    TaskImageAttribution,
    WindowedLoadSnapshot,
    derive_physical_symbol,
    derive_variant_digest,
    parse_physical_symbol,
)
from mindie_agent.contracts.kernel import (
    DEVICE_EVIDENCE_KINDS,
    KERNEL_CODEC,
    BuildArtifact,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    CapturedTask,
    DeviceLoad,
    DevicePlan,
    DeviceVerification,
    Dispatch,
    DispatchLog,
    ExecutionMatch,
    ExpectedInvocation,
    InvocationKey,
    LoadLog,
    MatchStatus,
    ParameterABI,
    Worker,
)
from mindie_agent.contracts.reconciliation import ObservedKernelRecord, ReconciliationCoreType
from mindie_agent.core.artifacts import VerifiedRunArtifact
from mindie_agent.kernel.build import validate_device_elf, validate_entries

__all__ = (
    "ActiveLoadBuffer",
    "HitLoadCrossCheck",
    "PendingDeviceLoad",
    "PhysicalSymbolMapping",
    "TaskImageAttribution",
    "WindowedLoadSnapshot",
    "derive_physical_symbol",
    "derive_variant_digest",
    "parse_physical_symbol",
    "physical_symbol_for_variant",
    "read_tasks",
    "reverse_attribute_tasks",
    "validate_physical_symbol_elf",
    "verify_hit_receipt_against_device_loads",
    "verify_jit_run",
    "verify_run",
    "verify_runs",
)

_T = TypeVar("_T")


def _ns(value: str) -> int:
    us = Decimal(value.strip())
    if not us.is_finite() or not 0 <= us < 2**55:
        raise ValueError("invalid device timestamp or duration")
    return round(us * 1000)


def read_tasks(data: bytes, digest: str) -> tuple[ObservedKernelRecord, ...]:
    """Consume the unfiltered msprof op_summary, preserving repeated task IDs and occurrences."""
    csv_input = io.StringIO(data.decode("utf-8-sig"), newline="")
    rows = csv.DictReader(csv_input, strict=True)
    required = {"Device_id", "Task ID", "Stream ID", "Op Name", "Task Type",
                "Task Start Time(us)", "Task Duration(us)", "Model ID"}
    tasks = []
    try:
        header = rows.fieldnames
        if not header or len(header) != len(set(header)) or not required.issubset(header):
            raise ValueError("missing or ambiguous op_summary columns")
        for i, row in enumerate(rows, start=2):
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f"incomplete task row {i}")
            device, stream, task = (int(row[k]) for k in ("Device_id", "Stream ID", "Task ID"))
            start = _ns(row["Task Start Time(us)"])
            duration = _ns(row["Task Duration(us)"])
            kind, name = row["Task Type"].strip(), row["Op Name"].strip()
            if min(device, stream, task) < 0 or not duration or not name or not kind:
                raise ValueError(f"invalid device task {i}")
            core: ReconciliationCoreType | None = None
            if kind in {"MIX_AIC", "MIX_AIV", "MIX"}:
                core = "MIX"
            elif kind in {"AI_CORE", "AIC"}:
                core = "AIC"
            elif kind in {"AI_VECTOR_CORE", "AIV"}:
                core = "AIV"
            model = row["Model ID"].strip()
            tasks.append(ObservedKernelRecord(
                name=name, kernel_type=kind, core_type=core, start_ns=start, duration_us=duration / 1000,
                duration_ns=duration, device_id=device, stream_id=stream, task_id=task,
                source_filename="op_summary.csv", source_row_index=i, supporting_capture_sha256s=(digest,),
                graph_model_id=None if model in {"N/A", "4294967295"} else model,
            ))
    except (csv.Error, InvalidOperation, OverflowError) as exc:
        raise ValueError("invalid op_summary data") from exc
    return tuple(tasks)


def _single(refs: Sequence[VerifiedRunArtifact], kind: str, cls: type[_T]) -> _T:
    found = [r.content for r in refs if r.ref.kind == kind]
    if len(found) != 1:
        raise ValueError(f"missing or ambiguous {kind}")
    decoded = KERNEL_CODEC.loads(found[0], expect=cls)
    if not isinstance(decoded, cls):
        raise ValueError(f"invalid {kind}")
    return decoded


def _blobs(refs: Sequence[VerifiedRunArtifact], kind: str, expected: set[str]) -> dict[str, bytes]:
    objects = [r for r in refs if r.ref.kind == kind]
    result = {r.ref.sha256: r.content for r in objects}
    if len(result) != len(objects) or expected != result.keys():
        raise ValueError(f"missing, duplicate or unexpected {kind} bytes")
    return result


def _check_loads(
    manifest: BuildManifest, plan: DevicePlan, log: LoadLog, images: dict[str, bytes],
) -> tuple[dict[tuple[Worker, int, int], DeviceLoad], set[tuple[str, str]]]:
    used = {(e.key.worker, e.build_key, e.entry) for e in plan.expected}
    builds = {a.build_key: a for a in manifest.artifacts}
    if builds.keys() != {e.build_key for e in plan.expected}:
        raise ValueError("device builds differ from frozen plan")
    permitted = set()
    mixes: set[tuple[str, str]] = set()
    for art in manifest.artifacts:
        data = images[art.artifact_sha256]
        image = validate_device_elf(data, art.entries, art.abi)
        mixes.update((art.build_key, name) for name in validate_entries(image.metadata, art.entries))
        if art.mode is not BuildMode.RELEASE:
            raise ValueError("instrumented device ELF cannot support release evidence")
    for worker, key, entry in used:
        a = builds[key]
        if entry not in a.entries:
            raise ValueError("expected entry absent from build")
        key_identity = (worker, entry, a.artifact_sha256, a.abi.digest)
        if key_identity in permitted:
            raise ValueError("ambiguous build keys for identical loaded bytes, ABI and entry")
        permitted.add(key_identity)
    loads = {}
    identities = set()
    functions = set()
    modules: dict[tuple[Worker, int], tuple[str, int, int]] = {}
    previous: dict[tuple[Worker, str], DeviceLoad] = {}
    for load in sorted(log.loads, key=lambda item: item.loaded_ns):
        if load.load_rc != 0 or load.lookup_rc != 0:
            raise ValueError("failed device load or function lookup")
        identity = load.worker, load.entry, load.device_sha256, load.abi_sha256
        if identity not in permitted:
            raise ValueError("worker, device digest, entry or ABI differs from build manifest")
        slot = load.worker, load.entry
        if slot in previous and previous[slot].unloaded_ns > load.loaded_ns:
            raise ValueError("ambiguous overlapping loads for the same logical entry")
        previous[slot] = load
        function = load.worker, load.function_generation
        module = load.worker, load.module_generation
        lifetime = load.device_sha256, load.loaded_ns, load.unloaded_ns
        if function in functions or modules.setdefault(module, lifetime) != lifetime:
            raise ValueError("ambiguous device function or module generation")
        functions.add(function)
        identities.add(identity)
        loads[load.worker, load.module_generation, load.function_generation] = load
    if identities != permitted:
        raise ValueError("missing expected worker device load")
    return loads, mixes


def _observe(
    tasks: Sequence[ObservedKernelRecord], windows: Sequence[Dispatch], entries: set[str],
    observations: dict[InvocationKey, list[ObservedKernelRecord]], problems: list[str],
) -> None:
    """One sorted sweep per worker. A raw task may cover at most one expectation."""
    ordered = sorted(windows, key=lambda w: w.start_ns)
    active: list[Dispatch] = []
    cursor = 0
    for task in sorted(tasks, key=lambda t: t.start_ns):
        start, end = task.interval_ns
        while cursor < len(ordered) and ordered[cursor].start_ns <= start:
            active.append(ordered[cursor])
            cursor += 1
        active = [w for w in active if w.end_ns > start]
        owners = [w for w in active if w.end_ns >= end and (
            w.key.worker.device, w.stream_id, w.task_id
        ) == (task.device_id, task.stream_id, task.task_id)]
        if len(owners) == 1:
            observations[owners[0].key].append(task)
        elif owners:
            problems.append(f"ambiguous:task_row={task.source_row_index}")
        elif active or task.name in entries or (cursor < len(ordered) and ordered[cursor].start_ns < end):
            problems.append(f"excess:task_row={task.source_row_index}:{task.name}")


def _match(
    expected: ExpectedInvocation, artifact: BuildArtifact, dispatches: list[Dispatch],
    stale: bool, records: list[ObservedKernelRecord],
    loads: dict[tuple[Worker, int, int], DeviceLoad],
    captures: dict[tuple[Worker, int, int, int], list[CapturedTask]],
    is_mix: bool,
) -> ExecutionMatch:
    key = expected.key
    match = ExecutionMatch(key, MatchStatus.MISSING, expected.entry, tuple(records), expected.build_key, tuple(dispatches))
    if not dispatches:
        return replace(match, status=MatchStatus.STALE_GRAPH_GEN) if stale else match
    if len(dispatches) > 1:
        status = MatchStatus.AMBIGUOUS if len({d.function_generation for d in dispatches}) > 1 else MatchStatus.DUPLICATE
        return replace(match, status=status)
    w = dispatches[0]
    load = loads.get((key.worker, w.module_generation, w.function_generation))
    if load is None:
        return replace(match, status=MatchStatus.WRONG_ARTIFACT)
    match = replace(match, device_sha256=load.device_sha256)
    if (load.device_sha256, load.entry, load.abi_sha256) != (
        artifact.artifact_sha256, expected.entry, artifact.abi.digest,
    ) or not load.loaded_ns <= w.start_ns < w.end_ns <= load.unloaded_ns:
        return replace(match, status=MatchStatus.WRONG_ARTIFACT)
    if key.graph_generation is not None:
        tasks = captures[key.worker, key.graph_generation, w.stream_id, w.task_id]
        if not tasks:
            return replace(match, status=MatchStatus.STALE_GRAPH_GEN)
        if len(tasks) != 1:
            return replace(match, status=MatchStatus.AMBIGUOUS)
        task = tasks[0]
        if (task.module_generation, task.function_generation) != (w.module_generation, w.function_generation) or any(
            r.graph_model_id is not None and r.graph_model_id != str(task.model_id) for r in records
        ):
            return replace(match, status=MatchStatus.STALE_GRAPH_GEN)
    if not records:
        return match
    if len(records) != 1:
        return replace(match, status=MatchStatus.DUPLICATE)
    if key.graph_generation is None and records[0].graph_model_id is not None:
        return replace(match, status=MatchStatus.STALE_GRAPH_GEN)
    accepted_cores = {"MIX"} if is_mix else {"AIV", "AIC"}
    if records[0].name != expected.entry or records[0].core_type not in accepted_cores:
        return replace(match, status=MatchStatus.AMBIGUOUS)
    return replace(match, status=MatchStatus.MATCHED)


def _check_entry_order(
    matches: tuple[ExecutionMatch, ...],
    captures: dict[tuple[Worker, int, int, int], list[CapturedTask]],
) -> tuple[ExecutionMatch, ...]:
    """Check relative order only where the plan and one physical stream impose it.

    Swapping two uses of one function preserves the loaded digest, task set and
    multiplicities. The frozen ordinals must also agree with device time and,
    for the same replay, the native capture sequence. Distinct streams may overlap.
    """
    groups: dict[tuple[InvocationKey, int], list[ExecutionMatch]] = defaultdict(list)
    for match in matches:
        if match.status is MatchStatus.MATCHED:
            region = replace(match.key, entry_ordinal=0)
            groups[region, match.dispatches[0].stream_id].append(match)
    ambiguous: set[InvocationKey] = set()
    for (region, stream), group in groups.items():
        group.sort(key=lambda item: item.key.entry_ordinal)
        for first, second in zip(group, group[1:], strict=False):
            left, right = first.dispatches[0], second.dispatches[0]
            ordered = first.observations[0].start_ns < second.observations[0].start_ns
            generation = region.graph_generation
            if generation is not None and max(left.start_ns, right.start_ns) < min(left.end_ns, right.end_ns):
                a, = captures[region.worker, generation, stream, left.task_id]
                b, = captures[region.worker, generation, stream, right.task_id]
                ordered = ordered and a.sequence < b.sequence
            if not ordered:
                ambiguous.update((first.key, second.key))
    return tuple(replace(m, status=MatchStatus.AMBIGUOUS) if m.key in ambiguous else m for m in matches)


def verify_run(
    refs: Sequence[VerifiedRunArtifact],
    run: str,
    source_sha256: str,
    *,
    expected_ranks: frozenset[int] | None = None,
) -> DeviceVerification:
    """Verify one complete candidate run. Never infer the denominator from a trace."""
    for item in refs:
        if (item.ref.run_id != run or item.ref.kind not in DEVICE_EVIDENCE_KINDS
                or item.ref.schema != f"mindie-{item.ref.kind}/1"
                or hashlib.sha256(item.content).hexdigest() != item.ref.sha256):
            raise ValueError("misbound or corrupt device evidence")
    manifest = _single(refs, "device_build_manifest", BuildManifest)
    plan = _single(refs, "device_plan", DevicePlan)
    if manifest.source_sha256 != source_sha256 or plan.source_sha256 != source_sha256:
        raise ValueError("device plan or build source differs from experiment fingerprint")
    if manifest.specialized_source_set != plan.specialized_source_set:
        raise ValueError("device plan and build manifest disagree on specialized_source_set")
    if manifest.specialized_source_set is not None and (
        manifest.specialized_source_set.effective_source_digest != source_sha256
    ):
        raise ValueError("specialized_source_set effective_source_digest differs from experiment fingerprint")
    workers = {e.key.worker for e in plan.expected}
    if any(w.run != run for w in workers):
        raise ValueError("wrong run in device plan")
    if expected_ranks is not None:
        if not expected_ranks or any(type(r) is not int or r < 0 for r in expected_ranks):
            raise ValueError("expected_ranks must be a nonempty frozenset of non-negative integers")
        observed_ranks = {w.rank for w in workers}
        missing = sorted(expected_ranks - observed_ranks)
        if missing:
            raise ValueError(f"missing expected rank(s) in multi-rank device evidence: {missing}")
    images = _blobs(refs, "device_elf", {a.artifact_sha256 for a in manifest.artifacts})
    loads, mixes = _check_loads(manifest, plan, _single(refs, "device_loads", LoadLog), images)
    log = _single(refs, "device_dispatch", DispatchLog)
    traces = _blobs(refs, "device_trace", {t.sha256 for t in log.traces})
    if len(log.traces) != len(traces) or len(log.traces) != len(workers) or workers != {s.worker for s in log.traces}:
        raise ValueError("one independent trace required for each worker incarnation")

    builds = {a.build_key: a for a in manifest.artifacts}
    problems: list[str] = []
    expected = {e.key for e in plan.expected}
    by_key: dict[InvocationKey, list[Dispatch]] = defaultdict(list)
    by_worker: dict[Worker, list[Dispatch]] = defaultdict(list)
    captures: dict[tuple[Worker, int, int, int], list[CapturedTask]] = defaultdict(list)
    observations: dict[InvocationKey, list[ObservedKernelRecord]] = defaultdict(list)
    used = set()
    graph_tasks: set[tuple[Worker, int, int, int]] = set()
    replay_counts: dict[tuple[Worker, int, int], Counter[tuple[int, int]]] = defaultdict(Counter)
    graph_span: dict[tuple[Worker, int], tuple[int, int]] = {}
    for w in log.windows:
        if w.key not in expected:
            problems.append(f"excess:dispatch:{w.key}")
        by_key[w.key].append(w)
        by_worker[w.key.worker].append(w)
        used.add((w.key.worker, w.module_generation, w.function_generation))
        generation = w.key.graph_generation
        if generation is not None:
            graph_tasks.add((w.key.worker, generation, w.stream_id, w.task_id))
            replay_counts[w.key.worker, generation, w.key.step][w.stream_id, w.task_id] += 1
            graph = w.key.worker, generation
            start, end = graph_span.get(graph, (w.start_ns, w.end_ns))
            graph_span[graph] = min(start, w.start_ns), max(end, w.end_ns)
    if used != loads.keys():
        problems.append("unmatched load or dispatch generation")
    models: dict[tuple[Worker, int], int] = {}
    members: dict[tuple[Worker, int], set[tuple[int, int]]] = defaultdict(set)
    occupied = set()
    for task in log.captures:
        binding = task.worker, task.graph_generation, task.stream_id, task.task_id
        capture = task.worker, task.graph_generation
        if (models.setdefault(capture, task.model_id) != task.model_id
                or (capture, task.sequence) in occupied):
            problems.append("ambiguous:graph_task")
        occupied.add((capture, task.sequence))
        captures[binding].append(task)
        members[capture].add((task.stream_id, task.task_id))
        load = loads.get((task.worker, task.module_generation, task.function_generation))
        if capture in graph_span:
            start, end = graph_span[capture]
            if load is None or load.loaded_ns > start or load.unloaded_ns < end:
                problems.append("stale_graph_gen:module retired within graph lifetime")
    if graph_tasks != captures.keys():
        problems.append("stale_graph_gen:unmatched captured task")
    for (worker, generation, step), counts in replay_counts.items():
        # A replay invokes every captured task, even when the plan omitted a
        # repeated entry. Preserve multiplicity when the graph runs twice in a step.
        if counts.keys() != members[worker, generation] or len(set(counts.values())) != 1:
            problems.append(f"incomplete_replay:{worker}:{generation}:{step}")
    for trace in log.traces:
        records = read_tasks(traces[trace.sha256], trace.sha256)
        if any(t.device_id != trace.worker.device for t in records):
            raise ValueError("wrong device in trace")
        _observe(records, by_worker[trace.worker], {e.entry for e in plan.expected}, observations, problems)
    generations = {replace(k, graph_generation=None) for k in by_key}
    matches = tuple(
        _match(e, builds[e.build_key], by_key[e.key], replace(e.key, graph_generation=None) in generations,
               observations[e.key], loads, captures, (e.build_key, e.entry) in mixes)
        for e in plan.expected
    )
    matches = _check_entry_order(matches, captures)
    problems.extend(f"{m.status.value}:{m.key}" for m in matches if m.status is not MatchStatus.MATCHED)
    return DeviceVerification(True, matches, tuple(problems))


def verify_runs(
    evidence: Iterable[VerifiedRunArtifact],
    runs: frozenset[str],
    source_sha256: str,
    *,
    expected_ranks: frozenset[int] | None = None,
) -> DeviceVerification:
    grouped: dict[str, list[VerifiedRunArtifact]] = defaultdict(list)
    trace_runs: dict[str, str] = {}
    for item in evidence:
        if item.ref.kind in DEVICE_EVIDENCE_KINDS:
            if not item.ref.run_id:
                raise ValueError("device evidence without a run")
            if item.ref.kind == "device_trace" and trace_runs.setdefault(
                item.ref.sha256, item.ref.run_id
            ) != item.ref.run_id:
                raise ValueError("device trace reused across independent runs")
            grouped[item.ref.run_id].append(item)
    if not runs or runs != grouped.keys():
        raise ValueError("device coverage must include every candidate run and no other run")
    reports = [verify_run(grouped[run], run, source_sha256, expected_ranks=expected_ranks) for run in sorted(runs)]
    return DeviceVerification(
        all(r.loads_verified for r in reports), tuple(m for r in reports for m in r.matches),
        tuple(p for r in reports for p in r.problems),
    )


def physical_symbol_for_variant(
    logical_entry: str,
    template_id: str,
    specialization_params: Mapping[str, object] | Sequence[tuple[str, str]],
    *,
    is_mix: bool = False,
) -> PhysicalSymbolMapping:
    """Map logical kernel entry + pre-compile specialization params to unique `<entry>_v_<digest>`."""
    return derive_physical_symbol(logical_entry, template_id, specialization_params, is_mix=is_mix)


def validate_physical_symbol_elf(
    data: bytes,
    mapping: PhysicalSymbolMapping,
    abi: ParameterABI | None = None,
) -> ElfInfo:
    """Verify a device ELF carries the exact unique physical symbol and MIX pairing contract."""
    image = validate_device_elf(data, (mapping.physical_entry,), abi)
    mixes = validate_entries(image.metadata, (mapping.physical_entry,))
    is_actual_mix = mapping.physical_entry in mixes
    if is_actual_mix != mapping.is_mix:
        raise ValueError(
            f"MIX pairing mismatch for {mapping.physical_entry!r}: "
            f"expected is_mix={mapping.is_mix}, observed is_mix={is_actual_mix}"
        )
    return image


class ActiveLoadBuffer:
    """Buffer unclosed JIT load events and close canonical LoadLog records at true unload timestamps.

    Distinct physical symbols (`<entry>_v_<digestA>`, `<entry>_v_<digestB>`) may coexist during
    in-process `A -> B -> A` hot swaps while overlapping loads for the identical physical symbol
    on the same worker remain strictly forbidden.
    """

    __slots__ = ("_closed", "_last_closed_by_slot", "_open_by_mod", "_open_by_slot", "_seen_fns", "_seen_mods")

    def __init__(self) -> None:
        self._open_by_mod: dict[tuple[Worker, int], PendingDeviceLoad] = {}
        self._open_by_slot: dict[tuple[Worker, str], PendingDeviceLoad] = {}
        self._last_closed_by_slot: dict[tuple[Worker, str], DeviceLoad] = {}
        self._seen_mods: set[tuple[Worker, int]] = set()
        self._seen_fns: set[tuple[Worker, int]] = set()
        self._closed: list[DeviceLoad] = []

    def record_load(
        self,
        worker: Worker,
        *,
        logical_entry: str,
        physical_entry: str,
        device_sha256: str,
        abi_sha256: str,
        module_generation: int,
        function_generation: int,
        load_rc: int,
        lookup_rc: int,
        loaded_ns: int,
    ) -> PendingDeviceLoad:
        """Register an active device load before its physical unload timestamp is known."""
        pending = PendingDeviceLoad(
            worker=worker,
            logical_entry=logical_entry,
            physical_entry=physical_entry,
            device_sha256=device_sha256,
            abi_sha256=abi_sha256,
            module_generation=module_generation,
            function_generation=function_generation,
            load_rc=load_rc,
            lookup_rc=lookup_rc,
            loaded_ns=loaded_ns,
        )
        mod_key = (worker, module_generation)
        fn_key = (worker, function_generation)
        if mod_key in self._seen_mods or fn_key in self._seen_fns:
            raise ValueError("ambiguous device function or module generation")
        slot = (worker, physical_entry)
        if slot in self._open_by_slot:
            raise ValueError(f"ambiguous overlapping active loads for physical entry {physical_entry!r}")
        if slot in self._last_closed_by_slot and self._last_closed_by_slot[slot].unloaded_ns > loaded_ns:
            raise ValueError(f"overlapping load timestamp for physical entry {physical_entry!r}")
        self._seen_mods.add(mod_key)
        self._seen_fns.add(fn_key)
        self._open_by_mod[mod_key] = pending
        self._open_by_slot[slot] = pending
        return pending

    def record_unload(self, worker: Worker, module_generation: int, unloaded_ns: int) -> DeviceLoad:
        """Close an active load at its true physical unload timestamp after all references drain."""
        mod_key = (worker, module_generation)
        if mod_key not in self._open_by_mod:
            raise ValueError(f"unknown or already-closed active load for module_generation={module_generation}")
        pending = self._open_by_mod[mod_key]
        closed = pending.close(unloaded_ns)
        del self._open_by_mod[mod_key]
        del self._open_by_slot[worker, pending.physical_entry]
        self._last_closed_by_slot[worker, pending.physical_entry] = closed
        self._closed.append(closed)
        return closed

    def is_open(self, worker: Worker, module_generation: int) -> bool:
        return (worker, module_generation) in self._open_by_mod

    def open_loads(self) -> tuple[PendingDeviceLoad, ...]:
        return tuple(sorted(self._open_by_mod.values(), key=lambda item: (item.loaded_ns, item.module_generation)))

    def closed_loads(self) -> tuple[DeviceLoad, ...]:
        return tuple(sorted(self._closed, key=lambda item: (item.loaded_ns, item.module_generation)))

    def snapshot_window(self, observation_cutoff_ns: int) -> WindowedLoadSnapshot:
        """Emit an explicit observation-cutoff window snapshot without fabricating future unload times."""
        return WindowedLoadSnapshot(
            observation_cutoff_ns=observation_cutoff_ns,
            closed_loads=self.closed_loads(),
            open_loads=self.open_loads(),
        )

    def finalize_load_log(self) -> LoadLog:
        """Emit a closed canonical LoadLog once every buffered load has physically unloaded."""
        if self._open_by_mod:
            open_gens = sorted(gen for _, gen in self._open_by_mod)
            raise ValueError(f"cannot finalize LoadLog while active device loads remain unclosed: {open_gens}")
        return LoadLog(self.closed_loads())


def reverse_attribute_tasks(
    verification: DeviceVerification,
    symbol_mappings: Mapping[str, PhysicalSymbolMapping] | Sequence[PhysicalSymbolMapping] = (),
) -> tuple[TaskImageAttribution, ...]:
    """Reverse-attribute verified raw device tasks back to their exact physical image & logical variant."""
    if not verification.verified:
        raise ValueError(f"cannot reverse-attribute unverified run: {verification.problems}")
    if isinstance(symbol_mappings, Mapping):
        by_physical = dict(symbol_mappings)
    else:
        by_physical = {}
        for item in symbol_mappings:
            if item.physical_entry in by_physical:
                raise ValueError(f"duplicate physical symbol mapping: {item.physical_entry!r}")
            by_physical[item.physical_entry] = item

    attributions: list[TaskImageAttribution] = []
    for match in verification.matches:
        assert match.device_sha256 is not None
        dispatch = match.dispatches[0]
        obs = match.observations[0]
        if obs.source_row_index is None or obs.duration_ns is None:
            raise ValueError("observed device task missing source_row_index or duration_ns")
        physical_entry = match.entry
        if physical_entry in by_physical:
            mapping = by_physical[physical_entry]
            if mapping.physical_entry != physical_entry:
                raise ValueError(f"symbol mapping key mismatch for {physical_entry!r}")
            logical_entry = mapping.logical_entry
            variant_digest: str | None = mapping.variant_digest
        else:
            parsed = parse_physical_symbol(physical_entry)
            if parsed is not None:
                logical_entry, variant_digest = parsed
            else:
                logical_entry, variant_digest = physical_entry, None
        attributions.append(
            TaskImageAttribution(
                source_row_index=obs.source_row_index,
                device_id=obs.device_id,
                stream_id=obs.stream_id,
                task_id=obs.task_id,
                start_ns=obs.start_ns,
                duration_ns=obs.duration_ns,
                logical_entry=logical_entry,
                physical_entry=physical_entry,
                variant_digest=variant_digest,
                build_key=match.build_key,
                device_sha256=match.device_sha256,
                module_generation=dispatch.module_generation,
                function_generation=dispatch.function_generation,
                graph_generation=match.key.graph_generation,
                step=match.key.step,
            )
        )
    return tuple(attributions)


def verify_jit_run(
    refs: Sequence[VerifiedRunArtifact],
    run: str,
    source_sha256: str,
    *,
    symbol_mappings: Mapping[str, PhysicalSymbolMapping] | Sequence[PhysicalSymbolMapping] = (),
    allow_non_release: bool = False,
    require_specialized_source_set: bool = True,
) -> tuple[DeviceVerification, tuple[TaskImageAttribution, ...]]:
    """Verify a JIT multi-generation run and reverse-attribute every observed task to its physical image."""
    report = verify_run(refs, run, source_sha256)
    plan = _single(refs, "device_plan", DevicePlan)
    manifest = _single(refs, "device_build_manifest", BuildManifest)
    extra_problems: list[str] = []
    if require_specialized_source_set and (
        plan.specialized_source_set is None or manifest.specialized_source_set is None
    ):
        extra_problems.append("missing_specialized_source_set")
    if not allow_non_release:
        extra_problems.extend(
            f"non_release_artifact:{art.build_key}:{art.purpose.value}"
            for art in manifest.artifacts
            if art.purpose is not BuildPurpose.RELEASE
        )
    if extra_problems:
        combined = DeviceVerification(
            loads_verified=report.loads_verified,
            matches=report.matches,
            problems=(*report.problems, *extra_problems),
        )
        return combined, ()
    if not report.verified:
        return report, ()
    return report, reverse_attribute_tasks(report, symbol_mappings)


@dataclass(frozen=True, slots=True)
class HitLoadCrossCheck:
    """Cross-check verdict binding KernelHitTracker runtime receipts to verified DeviceLoad bytes."""

    passed: bool
    observed_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    observed_loaded_sha256s: tuple[str, ...]
    problems: tuple[str, ...]


def verify_hit_receipt_against_device_loads(
    receipt_path: Path | str,
    required_kernels: Sequence[str],
    load_log: LoadLog,
    *,
    expected_ranks: Sequence[int] | None = None,
    expected_run_id: str | None = None,
    expected_overlay_sha256: str | None = None,
    expected_loaded_sha256: str | None = None,
) -> HitLoadCrossCheck:
    """Cross-verify KernelHitTracker receipts against actual DeviceLoad SHA-256 records across all ranks.

    Fails closed on: missing measured loaded SHA, wrong loaded image SHA, missing rank,
    or discrepancy between KernelHitTracker and verified DeviceLoad entries.
    """
    from mindie_agent.kernel.target_kit.overlay_stacker import verify_hit_receipt

    loads_by_rank: dict[int, set[str]] = defaultdict(set)
    for item in load_log.loads:
        if item.load_rc == 0 and item.lookup_rc == 0:
            loads_by_rank[item.worker.rank].add(item.device_sha256)

    norm_expected_ranks: tuple[int, ...] = (
        tuple(sorted(set(expected_ranks)))
        if expected_ranks is not None
        else tuple(sorted(loads_by_rank))
    )
    check = verify_hit_receipt(
        Path(receipt_path),
        required_kernels,
        min_hits=1,
        expected_run_id=expected_run_id,
        expected_overlay_sha256=expected_overlay_sha256,
        expected_ranks=norm_expected_ranks if norm_expected_ranks else None,
        require_runtime_exec=True,
        expected_loaded_sha256=expected_loaded_sha256,
        require_loaded_sha256=True,
    )
    problems: list[str] = []
    if not check.passed and check.error:
        problems.append(check.error)

    missing_load_ranks = [r for r in norm_expected_ranks if r not in loads_by_rank]
    if missing_load_ranks:
        problems.append(f"missing_rank_in_device_loads:{missing_load_ranks}")

    for rank in norm_expected_ranks:
        receipt_shas = set(check.per_rank_loaded_sha256s.get(rank, ()))
        load_shas = loads_by_rank.get(rank, set())
        if not receipt_shas:
            problems.append(f"rank{rank}:missing_measured_loaded_sha_in_receipt")
        elif load_shas and not receipt_shas.issubset(load_shas):
            problems.append(
                f"rank{rank}:receipt_loaded_sha_mismatch:receipt={sorted(receipt_shas)}!=loads={sorted(load_shas)}"
            )
        if expected_loaded_sha256 is not None and load_shas and expected_loaded_sha256 not in load_shas:
            problems.append(
                f"rank{rank}:device_load_missing_expected_sha:{expected_loaded_sha256}"
            )

    missing_ranks = tuple(sorted(set(check.missing_ranks) | set(missing_load_ranks)))
    return HitLoadCrossCheck(
        passed=not problems and not missing_ranks,
        observed_ranks=check.observed_ranks,
        missing_ranks=missing_ranks,
        observed_loaded_sha256s=check.observed_loaded_sha256s,
        problems=tuple(dict.fromkeys(problems)),
    )
