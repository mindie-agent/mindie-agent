# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Streaming topology sweeps and disaggregated Prefill/Decode Pareto analysis.

[Role] Enumerate structural parallel candidates, stream deterministic rows,
  checkpoint/resume them as JSONL, statically reject impossible candidates
  before graph lowering, and compose P/D stage rates into a Pareto frontier.
[Invariants] ``sweep_topologies(iter(...))`` reconstructs the exact same report.
  Candidate identity is a pure hash of model/runtime, hardware, phase boundary
  and complete parallel spec. Screening estimates never masquerade as full SLA
  rows. JSONL rows are written before they are yielded.
[Timeouts & Locks]
  Cooperative monotonic deadlines in-process; an explicitly requested
  ``isolate_workers`` run wraps hardware materialization, capacity checks,
  lowering and execution in one killable child process.  No threads.
[Side-Effect Policy]
  Input cases are never mutated. Only the explicit ``output_jsonl`` path is
  written, one compact line per evaluated row.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import BinaryIO, TypeAlias, TypedDict, TypeVar, Unpack

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.runtime.engine import (
    ACTIVE_DEADLINE_MONO,
    check_active_deadline,
)
from mindie_agent.sim.schema.common import (
    ModelingError,
    SimulationDeadlineExceeded,
    UnmodeledCapabilityError,
)
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.scenario_contracts import missing_scenario_error
from mindie_agent.sim.sweep.engine import (
    B1_STAGE,
    CANDIDATE_ID_KEY,
    DEFAULT_MAX_SEQUENCES,
    FULL_STAGE,
    LOCKED_PROGRAM_ERROR,
    LOCKED_STAGE,
    STATIC_STAGE,
    CandidateCapacity,
    CandidateTask,
    ScreenStep,
    StaticCandidate,
    SweepEvaluationCache,
    SweepProbe,
    SweepRow,
    _parallel_short,
    _sweep_integer,
    _sweep_number,
    b1_screen,
    c11_backend_active,
    compute_pareto_frontier,
    compute_sweep_candidate_id,
    enumerate_case_candidates,
    evaluate_candidate_worker,
    full_row,
    kv_replication_fields,
    parallel_report,
    project_replica_row,
    resume_key,
    set_deadline,
    static_row,
    timeout_row,
    validate_candidate_statically,
)
from mindie_agent.sim.sweep.mapreduce import (
    GRANTED_WORKERS_ENV as GRANTED_WORKERS_ENV,
)
from mindie_agent.sim.sweep.mapreduce import (
    MAX_GRANTED_WORKERS as MAX_GRANTED_WORKERS,
)
from mindie_agent.sim.sweep.mapreduce import (
    MIN_GRANTED_WORKERS as MIN_GRANTED_WORKERS,
)
from mindie_agent.sim.sweep.mapreduce import (
    BoundedMapPool,
    resolve_jobs,
)
from mindie_agent.sim.sweep.mapreduce import (
    map_ordered as map_ordered,
)
from mindie_agent.sim.sweep.mapreduce import (
    resolve_granted_workers as resolve_granted_workers,
)
from mindie_agent.sim.sweep.pd import (
    solve_optimal_deployment as solve_optimal_deployment,
)
from mindie_agent.sim.sweep.pd import (
    sweep_pd_disaggregation_ratios as sweep_pd_disaggregation_ratios,
)
from mindie_agent.sim.sweep.resize import (
    check_pos_float,
    check_pos_int,
    materialize_machine_for_devices,
    resolve_ranks_per_node,
    topology_context_eligible,
)
from mindie_agent.sim.sweep.stage import (
    STAGE_FULL,
    STAGE_SCREEN,
    CheckpointRef,
    SweepFinalist,
    _LockedPlan,
    checkpoint_stage_index,
    evaluate_finalists,
    finalist_capacity,
    open_checkpoint,
    read_checkpoint_row,
    retain_finalist,
    write_checkpoint_row,
)
from mindie_agent.sim.sweep.stage import (
    isolated_row as _isolated_row,
)
from mindie_agent.sim.sweep.stage import (
    locked_row as _locked_row,
)
from mindie_agent.sim.sweep.stage import (
    pareto_screen as _b1_pareto,
)
from mindie_agent.sim.sweep.stage import (
    prepare_locked_plan as _prepare_locked_plan,
)
from mindie_agent.sim.sweep.stage import (
    screen_row_meta as _screen_row_meta,
)
from mindie_agent.sim.sweep.stage import (
    validate_locked_arguments as _validate_locked_arguments,
)

Memory = CanonicalOriginSpine.Memory
DEFAULT_SLA_SCENARIOS = CanonicalOriginSpine.DEFAULT_SLA_SCENARIOS
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
solve_sla_sizing = CanonicalOriginSpine.solve_sla_sizing
local_tp_spans_dp = CanonicalOriginSpine.local_tp_spans_dp
parse_case = CanonicalOriginSpine.parse_case
_cohort_hw_signature = CanonicalOriginSpine.cohort_hardware_signature
_distinct_eval_cohorts = CanonicalOriginSpine.distinct_eval_cohorts

_materialize_machine_for_devices = materialize_machine_for_devices

MS_PER_S = 1000.0
_SweepCase: TypeAlias = CaseSpec | Mapping[str, JsonTree]
_SweepProgress: TypeAlias = Callable[[SweepRow], None]
_PlainRow: TypeAlias = dict[str, PlainJsonValue]
_ReportProgress: TypeAlias = Callable[[_PlainRow], None]
_ReportValue = TypeVar("_ReportValue", PlainJsonValue, JsonTree)


def _plain_sweep_row(row: Mapping[str, JsonTree]) -> dict[str, _ReportValue]:
    return {key: plain_json_value(value) for key, value in normalize_json_object(row).items()}


class _CandidateEvaluationKwargs(SweepProbe):
    common: Mapping[str, JsonTree]
    b_vram_max: int
    static: CandidateCapacity


def _validate_sweep_arguments(*, sla_ms: float, context: int, output_budget: int,
                              max_sequences_per_dp: int, phase: str,
                              scope: str, tokens_per_seq: int | None,
                              two_stage: bool, candidate_timeout_s: float | None,
                              resume: bool, output_jsonl: str | Path | None) -> None:
    check_pos_float("sla_ms", sla_ms)
    check_pos_int("context", context, minimum=0)
    check_pos_int("output_budget", output_budget, minimum=0)
    check_pos_int("max_sequences_per_dp", max_sequences_per_dp, minimum=1)
    if phase not in {"prefill", "decode"} or scope not in {"body", "model"}:
        raise ValueError(f"invalid_phase_or_scope:{phase}:{scope}")
    if tokens_per_seq is not None:
        check_pos_int("tokens_per_seq", tokens_per_seq, minimum=1)
    if candidate_timeout_s is not None:
        check_pos_float("candidate_timeout_s", candidate_timeout_s)
    if resume and output_jsonl is None:
        raise ValueError("resume_requires_output_jsonl")


def _derivation_key(parsed: CaseSpec) -> str:
    assumptions = {key: value for key, value in parsed.machine.assumptions if key.startswith("derivation.")}
    return json.dumps(assumptions, sort_keys=True, default=repr)


def _load_checkpoint_stages(path: Path) -> tuple[dict[str, CheckpointRef], dict[str, CheckpointRef]]:
    """Index committed latest and screen rows of an existing checkpoint."""
    if not path.exists():
        return {}, {}
    with path.open("r+b") as stream:
        return checkpoint_stage_index(stream)


def _checkpoint_path(
    output_jsonl: str | Path | None, checkpoint_jsonl: str | Path | None,
) -> str | Path | None:
    """Treat ``checkpoint_jsonl`` as the validated alias of ``output_jsonl``."""
    if checkpoint_jsonl is None:
        return output_jsonl
    if (output_jsonl is not None
            and Path(checkpoint_jsonl) != Path(output_jsonl)):
        raise ValueError("conflicting_checkpoint_paths")
    return checkpoint_jsonl


def _run_finalist_stage(
    items: Sequence[SweepFinalist], *, finalist_top_k: int, cache: SweepEvaluationCache,
    output_jsonl: str | Path | None, progress_callback: _SweepProgress | None,
    isolate_workers: bool, candidate_timeout_s: float | None, deadline_monotonic: float | None,
    phase: str, scope: str, context: int, q_tokens: int, emit_tokens: float, sla_ms: float,
    output_budget: int, max_sequences_per_dp: int,
) -> Iterator[SweepRow]:
    """Evaluate the retained finalists against the complete solver."""
    path = Path(output_jsonl) if output_jsonl is not None else None
    stream = open_checkpoint(path, True) if path is not None else None
    try:
        yield from evaluate_finalists(
            items, finalist_top_k=finalist_top_k, cache=cache, stream=stream,
            full_row_fn=partial(full_row, evaluate_step=cache.screen_step), progress_callback=progress_callback,
            isolate_workers=isolate_workers,
            candidate_timeout_s=candidate_timeout_s,
            deadline_monotonic=deadline_monotonic, phase=phase, scope=scope,
            context=context, q_tokens=q_tokens, emit_tokens=emit_tokens,
            sla_ms=sla_ms, output_budget=output_budget,
            max_sequences_per_dp=max_sequences_per_dp)
    finally:
        if stream is not None:
            stream.close()


def _resolve_sweep_scenario_inputs(
    parsed: CaseSpec,
    *,
    sla_ms: float | None,
    context: int | None,
    output_budget: int | None,
    phase: str,
    tokens_per_seq: int | None = None,
) -> tuple[float, int, int]:
    """Enforce Domain-1 fail-fast on sweep SLA/context/output_budget inputs."""
    resolved_output = output_budget
    if resolved_output is None:
        declared = parsed.runtime.stack_context.scenario_declared.value_or(True) is not False
        reqs = tuple(parsed.workload.requests or ())
        if declared and reqs and reqs[0].request_id != "__structure_probe__":
            resolved_output = int(reqs[0].output_tokens)
    resolved_sla = sla_ms
    if resolved_sla is None:
        if phase == "prefill":
            resolved_sla = parsed.slo.ttft_ms.value if parsed.slo.ttft_ms.present else None
        elif parsed.slo.tpot_ms.present:
            _, emit_tokens = _resolve_speculative_tokens(
                parsed,
                output_budget=int(resolved_output or 0),
                tokens_per_seq=tokens_per_seq,
                emitted_tokens_per_seq=None,
                phase="decode",
            )
            if emit_tokens is None:
                raise ModelingError("speculative_acceptance_length_required:sweep")
            resolved_sla = parsed.slo.tpot_ms.value * emit_tokens
    missing = [
        name for name, val in (
            ("sla_ms", resolved_sla),
            ("context", context),
            ("output_budget", resolved_output),
        ) if val is None
    ]
    if resolved_sla is None or context is None or resolved_output is None:
        raise missing_scenario_error(missing)
    return float(resolved_sla), int(context), int(resolved_output)


def _hardware_derivation_base(machine: Hardware) -> str:
    return next((val for key, val in reversed(machine.assumptions) if key == "derivation.base"), "")


def _derivation_row(machine: Hardware) -> SweepRow:
    die = machine.dies[0] if machine.dies else None
    vector_units = (
        next((count for name, count in reversed(die.resource_units) if name == "vector"), None)
        if die is not None else None
    )
    return {
        "sku": machine.sku,
        "aic_count": die.compute_units if die is not None else None,
        "aiv_count": vector_units,
        "memory_bytes": die.memory_bytes if die is not None else None,
        "assumptions": dict(machine.assumptions),
    }


class _SweepInputs(TypedDict, total=False):
    admission_mode: SimulationAdmissionMode
    candidates: Sequence[Mapping[str, JsonTree]] | None
    num_devices: int | None
    num_devices_grid: Sequence[int] | None
    sla_ms: float | None
    context: int | None
    phase: str
    scope: str
    tokens_per_seq: int | None
    output_budget: int | None
    max_sequences_per_dp: int
    allow_dp: bool
    allow_ep: bool
    allow_pp: bool
    allow_pcp: bool
    allow_dcp: bool
    candidate_tps: Sequence[int] | None
    ep_candidates: Sequence[int] | None
    pp_candidates: Sequence[int] | None
    pcp_candidates: Sequence[int] | None
    dcp_candidates: Sequence[int] | None
    hardware_derivations: Sequence[Mapping[str, JsonTree]] | None
    lock_parallel: bool
    fixed_parallel: Mapping[str, int] | None
    lock_program: bool
    two_stage: bool
    screen_step: ScreenStep
    candidate_timeout_s: float | None
    deadline_monotonic: float | None
    output_jsonl: str | Path | None
    resume: bool
    _locked_plan: _LockedPlan | None
    finalist_top_k: int | None
    checkpoint_jsonl: str | Path | None
    isolate_workers: bool
    jobs: int | str
    _finalist_sink: list[SweepFinalist] | None
    _raw_case: _SweepCase | None


class _SweepOptions(_SweepInputs, total=False):
    progress_callback: _SweepProgress | None


class _SweepReportOptions(_SweepInputs, total=False):
    progress_callback: _ReportProgress | None


def _sweep_hardware_derivations(
    base: CaseSpec, derivations: Sequence[Mapping[str, JsonTree]], **sweep_options: Unpack[_SweepOptions],
) -> Iterator[SweepRow]:
    output_jsonl = sweep_options.get("output_jsonl")
    resume = sweep_options.get("resume", False)
    raw_case = sweep_options.get("_raw_case", base)
    for derivation_index, derivation in enumerate(derivations):
        from mindie_agent.sim.hardware_derivation import derived_machine
        declare = dict(derivation)
        sku = str(declare.pop("sku", base.machine.sku or "derived"))
        derived = derived_machine(base.machine, {**declare, "sku": sku})
        sub_case = replace(base, machine=derived)
        sub_raw = (
            sub_case if "ranks_per_node" in declare
            else (raw_case if raw_case is not None else sub_case)
        )
        options = sweep_options.copy()
        options["output_jsonl"] = output_jsonl
        options["resume"] = resume or (output_jsonl is not None and derivation_index > 0)
        options["_raw_case"] = sub_raw
        for row in _sweep_topologies_iter(sub_case, **options):
            row["derived_sku"] = sku
            row["derivation"] = _derivation_row(derived)
            yield row


def _sweep_topologies_iter(
    case: _SweepCase, *,
    candidates: Sequence[Mapping[str, JsonTree]] | None = None,
    num_devices: int | None = None,
    num_devices_grid: Sequence[int] | None = None,
    sla_ms: float | None = None,
    context: int | None = None,
    phase: str = "decode",
    scope: str = "model",
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    tokens_per_seq: int | None = None,
    output_budget: int | None = None,
    max_sequences_per_dp: int = DEFAULT_MAX_SEQUENCES,
    allow_dp: bool = True,
    allow_ep: bool = True,
    allow_pp: bool = False,
    allow_pcp: bool = False,
    allow_dcp: bool = False,
    candidate_tps: Sequence[int] | None = None,
    ep_candidates: Sequence[int] | None = None,
    pp_candidates: Sequence[int] | None = None,
    pcp_candidates: Sequence[int] | None = None,
    dcp_candidates: Sequence[int] | None = None,
    hardware_derivations: Sequence[Mapping[str, JsonTree]] | None = None,
    lock_parallel: bool = False,
    fixed_parallel: Mapping[str, int] | None = None,
    lock_program: bool = False,
    two_stage: bool = False,
    screen_step: ScreenStep = CanonicalOriginSpine._evaluate_sla_step,
    candidate_timeout_s: float | None = None,
    deadline_monotonic: float | None = None,
    output_jsonl: str | Path | None = None,
    resume: bool = False,
    progress_callback: _SweepProgress | None = None,
    _locked_plan: _LockedPlan | None = None,
    finalist_top_k: int | None = None,
    checkpoint_jsonl: str | Path | None = None,
    isolate_workers: bool = False,
    jobs: int | str = 1,
    _finalist_sink: list[SweepFinalist] | None = None,
    _raw_case: _SweepCase | None = None,
) -> Iterator[SweepRow]:
    """[Cohesive-Pipeline] Stream deterministic candidate rows, optionally checkpointing each row."""
    output_jsonl = _checkpoint_path(output_jsonl, checkpoint_jsonl)
    if screen_step is not CanonicalOriginSpine._evaluate_sla_step and (
        not two_stage or lock_parallel or isolate_workers or output_jsonl is not None
    ):
        raise ModelingError("sweep_screen_step_requires_in_process_screen_without_checkpoint")
    if lock_program and not lock_parallel:
        raise ModelingError(LOCKED_PROGRAM_ERROR)
    raw_source = _raw_case if _raw_case is not None else case
    parsed_pre = parse_case(case if isinstance(case, CaseSpec) else normalize_json_object(case))
    sla_ms, context, output_budget = _resolve_sweep_scenario_inputs(
        parsed_pre, sla_ms=sla_ms, context=context,
        output_budget=output_budget, phase=phase,
        tokens_per_seq=tokens_per_seq,
    )
    _validate_sweep_arguments(
        sla_ms=sla_ms, context=context, output_budget=output_budget,
        max_sequences_per_dp=max_sequences_per_dp, phase=phase, scope=scope,
        tokens_per_seq=tokens_per_seq, two_stage=two_stage,
        candidate_timeout_s=candidate_timeout_s, resume=resume,
        output_jsonl=output_jsonl)
    if finalist_top_k is not None and (
            type(finalist_top_k) is not int or finalist_top_k < 1):
        raise ValueError("finalist_top_k_must_be_positive")
    assert_timing_supported = CanonicalOriginSpine.assert_timing_supported
    assert_timing_supported(parsed_pre, entry="sweep_topologies")
    finalist_sink = _finalist_sink
    if two_stage and finalist_top_k is not None and finalist_sink is None:
        finalist_sink = []
    owns_finalists = _finalist_sink is None and finalist_sink is not None
    devices_grid = tuple(int(item) for item in (num_devices_grid or ()))
    if devices_grid and num_devices is not None:
        raise ValueError("num_devices_and_grid_are_mutually_exclusive")
    if hardware_derivations:
        base = parse_case(case)
        base_q, base_emit = _resolve_speculative_tokens(
            base, output_budget=output_budget, tokens_per_seq=tokens_per_seq,
            emitted_tokens_per_seq=None, phase=phase)
        locked_for_derivations = _locked_plan
        if lock_parallel and locked_for_derivations is None:
            _validate_locked_arguments(
                base, candidates=candidates, fixed_parallel=fixed_parallel,
                num_devices=num_devices, candidate_tps=candidate_tps,
                ep_candidates=ep_candidates, pp_candidates=pp_candidates,
                pcp_candidates=pcp_candidates, dcp_candidates=dcp_candidates)
            locked_for_derivations = _prepare_locked_plan(
                base, sla_ms=sla_ms, context=context, phase=phase,
                scope=scope, tokens_per_seq=base_q,
                output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp, admission_mode=admission_mode)
        if base_emit is None:
            raise ModelingError("speculative_acceptance_length_required:sweep")
        yield from _sweep_hardware_derivations(
            base, hardware_derivations, output_jsonl=output_jsonl, resume=resume, admission_mode=admission_mode,
            _raw_case=raw_source,
            candidates=candidates, num_devices=num_devices, num_devices_grid=num_devices_grid,
            sla_ms=sla_ms, context=context, phase=phase, scope=scope,
            tokens_per_seq=tokens_per_seq, output_budget=output_budget,
            max_sequences_per_dp=max_sequences_per_dp,
            allow_dp=allow_dp, allow_ep=allow_ep, allow_pp=allow_pp,
            allow_pcp=allow_pcp, allow_dcp=allow_dcp,
            candidate_tps=candidate_tps, ep_candidates=ep_candidates,
            pp_candidates=pp_candidates, pcp_candidates=pcp_candidates,
            dcp_candidates=dcp_candidates, lock_parallel=lock_parallel,
            fixed_parallel=fixed_parallel, lock_program=lock_program,
            two_stage=two_stage, screen_step=screen_step, candidate_timeout_s=candidate_timeout_s,
            deadline_monotonic=deadline_monotonic, progress_callback=progress_callback,
            _locked_plan=locked_for_derivations,
            finalist_top_k=finalist_top_k, isolate_workers=isolate_workers,
            jobs=jobs, _finalist_sink=finalist_sink,
        )
        if owns_finalists and finalist_sink is not None and finalist_top_k is not None:
            yield from _run_finalist_stage(
                finalist_sink, finalist_top_k=finalist_top_k,
                cache=SweepEvaluationCache(screen_step=screen_step, admission_mode=admission_mode), output_jsonl=output_jsonl,
                progress_callback=progress_callback,
                isolate_workers=isolate_workers,
                candidate_timeout_s=candidate_timeout_s,
                deadline_monotonic=deadline_monotonic, phase=phase,
                scope=scope, context=context, q_tokens=base_q,
                emit_tokens=base_emit, sla_ms=sla_ms,
                output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp)
        return
    parsed = parsed_pre
    cache = SweepEvaluationCache(screen_step=screen_step, admission_mode=admission_mode)
    base_q, base_emit = _resolve_speculative_tokens(
        parsed, output_budget=output_budget, tokens_per_seq=tokens_per_seq,
        emitted_tokens_per_seq=None, phase=phase)
    if base_emit is None:
        raise ModelingError("speculative_acceptance_length_required:sweep")
    grids = devices_grid or ((num_devices,) if num_devices is not None
                             else (len(parsed.machine.dies),))
    for grid_index, grid in enumerate(grids):
        yield from _sweep_one_device_count(
                parsed, cache, devices=int(grid), candidates=candidates,
                sla_ms=sla_ms, context=context, phase=phase, scope=scope,
                output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp,
                allow_dp=allow_dp, allow_ep=allow_ep, allow_pp=allow_pp,
                allow_pcp=allow_pcp, allow_dcp=allow_dcp,
                dcp_candidates=dcp_candidates,
                candidate_tps=candidate_tps,
                ep_candidates=ep_candidates, pp_candidates=pp_candidates,
                pcp_candidates=pcp_candidates,
                lock_parallel=lock_parallel, fixed_parallel=fixed_parallel,
                two_stage=two_stage,
                candidate_timeout_s=candidate_timeout_s,
                deadline_monotonic=deadline_monotonic,
                output_jsonl=output_jsonl,
                resume=(resume or (output_jsonl is not None and grid_index > 0)),
                progress_callback=progress_callback, base_q=base_q,
                base_emit=base_emit, locked_plan=_locked_plan,
                finalist_top_k=finalist_top_k,
                isolate_workers=isolate_workers,
                jobs=jobs,
                finalist_sink=finalist_sink,
                raw_case=raw_source,
                pinned_devices=(num_devices is not None
                                or bool(devices_grid)))
    if owns_finalists and finalist_sink is not None and finalist_top_k is not None:
        yield from _run_finalist_stage(
            finalist_sink, finalist_top_k=finalist_top_k, cache=cache,
            output_jsonl=output_jsonl, progress_callback=progress_callback,
            isolate_workers=isolate_workers,
            candidate_timeout_s=candidate_timeout_s,
            deadline_monotonic=deadline_monotonic, phase=phase, scope=scope,
            context=context, q_tokens=base_q, emit_tokens=base_emit,
            sla_ms=sla_ms, output_budget=output_budget,
            max_sequences_per_dp=max_sequences_per_dp)


def sweep_topologies_iter(
    case: _SweepCase, *, progress_callback: Callable[[dict[str, _ReportValue]], None] | None = None,
    **options: Unpack[_SweepInputs],
) -> Iterator[dict[str, _ReportValue]]:
    """Stream JSON-ready candidate rows and forward progress from the same evaluations."""
    def report_progress(row: SweepRow) -> None:
        if progress_callback is not None:
            progress_callback(_plain_sweep_row(row))

    for row in _sweep_topologies_iter(
        case, **options, progress_callback=report_progress if progress_callback is not None else None,
    ):
        yield _plain_sweep_row(row)


_SWEEP_ONLY_CANDIDATE_KEYS = frozenset({"num_devices"})


def _candidate_parallel_spec(raw_candidate: Mapping[str, JsonTree]) -> ParallelSpec:
    """Parse one candidate mapping into its full canonical ``ParallelSpec``."""
    payload = {
        str(key): value for key, value in dict(raw_candidate).items()
        if str(key) not in _SWEEP_ONLY_CANDIDATE_KEYS
    }
    return ParallelSpec.from_mapping(normalize_json_object(payload))


def _parallel_batch_eval(
    parsed: CaseSpec, cache: SweepEvaluationCache, *, cand_list: Sequence[Mapping[str, JsonTree]],
    devices: int, pinned_devices: bool, phase: str, scope: str, context: int, base_q: int,
    base_emit: float, output_budget: int, sla_ms: float, max_sequences_per_dp: int,
    allow_dp: bool, allow_ep: bool, allow_pp: bool, allow_pcp: bool, two_stage: bool,
    fixed_parallel: Mapping[str, int] | None, checkpoint: Mapping[str, CheckpointRef],
    resume: bool, stream: BinaryIO | None, progress_callback: _SweepProgress | None,
    workers: int, deadline: Deadline | None, raw_case: _SweepCase | None = None,
) -> Iterator[SweepRow]:
    """Evaluate independent candidates in parallel using pickle-safe plain dicts."""
    from mindie_agent.sim.ir.bindings import canonical_json_value

    raw_val = canonical_json_value(parsed)
    case_dict = raw_val if isinstance(raw_val, dict) else {}
    raw_case_payload = (
        dict(raw_case) if isinstance(raw_case, Mapping) else None
    )
    probe: SweepProbe = {
        "phase": phase, "scope": scope, "context": int(context),
        "q_tokens": int(base_q), "emit_tokens": float(base_emit),
        "sla_ms": float(sla_ms), "output_budget": int(output_budget),
        "max_sequences_per_dp": int(max_sequences_per_dp),
    }
    prepared: list[tuple[SweepRow | None, SweepRow]] = []
    pending_indices: list[int] = []
    pending_tasks: list[CandidateTask] = []
    for raw_candidate in cand_list:
        cand_p = _candidate_parallel_spec(raw_candidate)
        part = (parsed.runtime.pp_layer_partition.value_or(())
                if len(parsed.runtime.pp_layer_partition.value_or(())) == cand_p.pp else ())
        cand_devices = (
            int(devices) if pinned_devices
            else _sweep_integer(raw_candidate["num_devices"]) if raw_candidate.get("num_devices")
            else cand_p.world_size
        )
        ranks = resolve_ranks_per_node(parsed, cand_devices, raw_case=raw_case)
        cand_id = compute_sweep_candidate_id(
            parsed, cand_p, cand_devices=cand_devices, ranks_per_node=ranks,
            phase=phase, scope=scope, context=context, q_tokens=base_q,
            emit_tokens=base_emit, output_budget=output_budget, sla_ms=sla_ms,
            max_sequences_per_dp=max_sequences_per_dp, lock_parallel=False,
            admission_mode=cache.admission_mode, ledger_sha256=cache.ledger_sha256)
        sweep_info: SweepRow = {
            "num_devices": int(cand_devices), "sla_ms": float(sla_ms),
            "context": int(context), "phase": phase, "scope": scope,
            "allow_dp": bool(allow_dp), "allow_ep": bool(allow_ep),
            "allow_pp": bool(allow_pp), "allow_pcp": bool(allow_pcp),
            "output_budget": int(output_budget),
            "emitted_tokens_per_seq": float(base_emit),
            "two_stage": bool(two_stage),
            "parallel_signature": str(fixed_parallel or {}),
        }
        if _hardware_derivation_base(parsed.machine):
            sweep_info["derived_row_fields"] = {
                "derived_sku": parsed.machine.sku, "derivation": _derivation_row(parsed.machine),
            }
        if resume and stream is not None and cand_id in checkpoint and checkpoint[cand_id].stage != STAGE_SCREEN:
            row = read_checkpoint_row(stream, checkpoint[cand_id], candidate_id=cand_id, cache=cache)
            if row is not None:
                prepared.append((row, sweep_info))
                continue
        common: SweepRow = {
            CANDIDATE_ID_KEY: cand_id,
            "parallel": _parallel_short(cand_p),
            "parallel_spec": parallel_report(cand_p),
            "num_devices": int(cand_devices),
            "ranks_per_node": int(ranks),
            **kv_replication_fields(parsed.model, cand_p),
        }
        pending_indices.append(len(prepared))
        pending_tasks.append({
            "case_dict": case_dict,
            "raw_case": raw_case_payload,
            "parallel_spec": cand_p.to_dict(),
            "num_devices": int(cand_devices),
            "part": tuple(part or ()),
            "common": common,
            "probe": probe,
            "admission_mode": cache.admission_mode,
        })
        prepared.append((None, sweep_info))
    if pending_tasks:
        pool_size = min(workers, len(pending_tasks))
        completed: dict[int, SweepRow] = {}

        def checkpoint_result(index: int, row: SweepRow) -> None:
            if completed:
                cache.model_spec_reuses += 1
            if row.get("evaluation_stage") == STATIC_STAGE:
                if row.get("feasibility_status") == "capacity_infeasible":
                    cache.static_capacity_rejections += 1
                else:
                    cache.static_topology_rejections += 1
            original_index = pending_indices[index]
            _screen_row_meta(row, cache, prepared[original_index][1])
            write_checkpoint_row(stream, row)
            completed[original_index] = row
            if progress_callback is not None:
                progress_callback(row)

        with (
            SimHeartbeatEmitter("sweep_topology", total=len(pending_tasks), active_workers=pool_size,
                                c11_active=c11_backend_active()) as heartbeat,
            BoundedMapPool(granted_workers=pool_size, max_tasks=len(pending_tasks),
                           deadline=deadline, progress_cb=heartbeat.update) as pool,
        ):
            result = pool.map_ordered(evaluate_candidate_worker, pending_tasks, deadline=deadline,
                                      allow_partial_on_deadline=True,
                                      on_item_complete=checkpoint_result)
        for index, (saved_row, sweep_info) in enumerate(prepared):
            if saved_row is not None:
                _screen_row_meta(saved_row, cache, sweep_info)
                yield saved_row
            elif index in completed:
                yield completed[index]
        if deadline is not None and result.budget_exceeded:
            raise TimeoutError("sweep_outer_deadline_exceeded")
        return
    for saved_row, sweep_info in prepared:
        if saved_row is not None:
            _screen_row_meta(saved_row, cache, sweep_info)
            yield saved_row


def _sweep_candidate_description(
    parsed: CaseSpec, raw_candidate: Mapping[str, JsonTree], locked: _LockedPlan | None, *,
    cache: SweepEvaluationCache,
    devices: int, pinned_devices: bool, phase: str, scope: str, context: int,
    base_q: int, base_emit: float, output_budget: int, sla_ms: float, max_sequences_per_dp: int,
    lock_parallel: bool, allow_dp: bool, allow_ep: bool, allow_pp: bool, allow_pcp: bool,
    two_stage: bool, fixed_parallel: Mapping[str, int] | None, raw_case: _SweepCase | None = None,
) -> tuple[ParallelSpec, int, tuple[int, ...], int, str, SweepRow]:
    if locked is None:
        cand_p = _candidate_parallel_spec(raw_candidate)
        part = (parsed.runtime.pp_layer_partition.value_or(())
                if len(parsed.runtime.pp_layer_partition.value_or(())) == cand_p.pp
                else ())
        if pinned_devices:
            cand_devices = int(devices)
        elif raw_candidate.get("num_devices"):
            cand_devices = _sweep_integer(raw_candidate["num_devices"])
        else:
            cand_devices = cand_p.world_size
    else:
        cand_p = locked["parallel"]
        cand_devices = cand_p.world_size
        part = locked["pp_layer_partition"]
    ranks = resolve_ranks_per_node(parsed, cand_devices, raw_case=raw_case)
    cand_id = compute_sweep_candidate_id(
        parsed, cand_p, cand_devices=cand_devices,
        ranks_per_node=ranks, phase=phase, scope=scope,
        context=context, q_tokens=base_q, emit_tokens=base_emit,
        output_budget=output_budget, sla_ms=sla_ms,
        max_sequences_per_dp=max_sequences_per_dp,
        lock_parallel=lock_parallel, locked_plan=locked, two_stage=two_stage,
        admission_mode=cache.admission_mode, ledger_sha256=cache.ledger_sha256)
    sweep_info: SweepRow = {
        "num_devices": int(cand_devices), "sla_ms": float(sla_ms),
        "context": int(context), "phase": phase, "scope": scope,
        "allow_dp": bool(allow_dp), "allow_ep": bool(allow_ep),
        "allow_pp": bool(allow_pp), "allow_pcp": bool(allow_pcp),
        "output_budget": int(output_budget),
        "emitted_tokens_per_seq": float(base_emit),
        "two_stage": bool(two_stage),
        "parallel_signature": str(fixed_parallel or {}),
    }
    if _hardware_derivation_base(parsed.machine):
        sweep_info["derived_row_fields"] = {
            "derived_sku": parsed.machine.sku, "derivation": _derivation_row(parsed.machine),
        }
    return cand_p, cand_devices, part, ranks, cand_id, sweep_info


def _evaluate_validated_sweep_candidate(
    parsed: CaseSpec, cache: SweepEvaluationCache, cand_p: ParallelSpec, part: Sequence[int],
    common: SweepRow, static: StaticCandidate, sweep_info: SweepRow, promoted: list[SweepFinalist], *,
    phase: str, scope: str, context: int, base_q: int, base_emit: float, sla_ms: float,
    output_budget: int, max_sequences_per_dp: int, two_stage: bool, cand_devices: int,
    ranks: int, cand_id: str, started: float,
) -> SweepRow:
    if not static["ok"]:
        if static["kind"] == "capacity":
            cache.static_capacity_rejections += 1
        else:
            cache.static_topology_rejections += 1
        row = static_row(
            common, reason=str(static["reason"]),
            kind=str(static["kind"]),
            elapsed_ms=(time.monotonic() - started) * MS_PER_S)
    else:
        cand_case = static["case"]
        b_vram = int(static["b_vram_max_joint"])
        eff_max = min(int(max_sequences_per_dp), b_vram)
        args = _CandidateEvaluationKwargs(
            common=common, phase=phase, scope=scope,
            context=context, q_tokens=base_q,
            emit_tokens=base_emit, sla_ms=sla_ms,
            output_budget=output_budget,
            max_sequences_per_dp=max_sequences_per_dp,
            b_vram_max=b_vram, static=static)
        if two_stage:
            row = b1_screen(
                parsed, cand_case, cand_p, screen_step=cache.screen_step, admission_mode=cache.admission_mode, **args)
            if row["b1_screen_eligible"]:
                promoted.append(SweepFinalist(
                    dict(row), parsed, cand_case, tuple(part or ()), sweep_info=sweep_info,
                ))
        else:
            key = None
            if (cand_case.machine.homogeneous
                    and not cand_p.ep_spans_dp
                    and not local_tp_spans_dp(cand_p)
                    and not cand_p.cp_spans_dp
                    and not cand_p.rank_table.present
                    and int(cand_p.external_dp) == 1
                    and len(_distinct_eval_cohorts(cand_case)) == 1):
                cohort_sig = _cohort_hw_signature(cand_case, (0,))
                key = (
                    _derivation_key(parsed), cohort_sig, phase, scope,
                    int(context), int(base_q), float(base_emit),
                    int(output_budget), float(sla_ms), eff_max,
                    int(cand_p.tp), int(cand_p.ep),
                    int(cand_p.pp), int(cand_p.pcp),
                    int(cand_p.cp),
                    str(cand_p.pcp_lane_policy),
                    str(cand_p.cp_plan),
                    str(cand_p.prefill_cp_plan or ""),
                    str(cand_p.decode_cp_plan or ""),
                    bool(cand_p.enable_dsa_cp),
                    cand_p.expert_tp,
                    cand_p.expert_dp,
                    cand_p.linear_sharding,
                    int(cand_p.redundant_experts_per_rank),
                    tuple(part or ()),
                )
            base_row = (cache.replica_result(key)
                        if key is not None else None)
            if base_row is not None:
                row = project_replica_row(
                    base_row, cand_p=cand_p,
                    devices=cand_devices,
                    ranks_per_node=ranks,
                    candidate_id=cand_id)
            else:
                row = full_row(
                    parsed, cand_case, cand_p, admission_mode=cache.admission_mode, **args)
                if key is not None:
                    cache.store_replica_result(key, row)
    return row


def _run_sweep_candidate(
    parsed: CaseSpec, cache: SweepEvaluationCache, cand_p: ParallelSpec, cand_devices: int,
    part: Sequence[int], ranks: int, cand_id: str, sweep_info: SweepRow, promoted: list[SweepFinalist], *,
    locked: _LockedPlan | None, index: int, phase: str, scope: str, context: int, base_q: int,
    base_emit: float, sla_ms: float, output_budget: int, max_sequences_per_dp: int, two_stage: bool,
    isolate_workers: bool, candidate_timeout_s: float | None, deadline_monotonic: float | None,
    stream: BinaryIO | None, progress_callback: _SweepProgress | None, raw_case: _SweepCase | None = None,
) -> Iterator[SweepRow]:
    common: SweepRow = {
        CANDIDATE_ID_KEY: cand_id,
        "parallel": _parallel_short(cand_p),
        "parallel_spec": parallel_report(cand_p),
        "num_devices": int(cand_devices),
        "ranks_per_node": int(ranks),
        **kv_replication_fields(parsed.model, cand_p),
    }
    token = set_deadline(candidate_timeout_s, deadline_monotonic)
    started = time.monotonic()
    try:
        check_active_deadline()
        if locked is not None:
            row = _locked_row(
                parsed, locked, sla_ms=sla_ms,
                output_budget=output_budget, devices=cand_devices,
                ranks_per_node=ranks)
            row.update(common)
            row.update({"elapsed_ms": (time.monotonic() - started) * MS_PER_S})
        elif isolate_workers and candidate_timeout_s is not None:
            row = _isolated_row(
                parsed, cand_p, cand_devices, part, common, phase,
                scope, context, base_q, base_emit, sla_ms,
                output_budget, max_sequences_per_dp,
                stage=(STAGE_SCREEN if two_stage else STAGE_FULL),
                timeout_s=candidate_timeout_s,
                deadline_monotonic=deadline_monotonic,
                raw_case=raw_case, admission_mode=cache.admission_mode)
            if row.get("evaluation_stage") == STATIC_STAGE:
                if row.get("feasibility_status") == "capacity_infeasible":
                    cache.static_capacity_rejections += 1
                else:
                    cache.static_topology_rejections += 1
            elif two_stage and row["b1_screen_eligible"]:
                promoted.append(SweepFinalist(
                    dict(row), parsed, part=tuple(part or ()), raw_case=raw_case, sweep_info=sweep_info,
                ))
        else:
            raw_for_resize = raw_case if raw_case is not None else parsed
            machine = cache.machine(
                _derivation_key(parsed), cand_devices,
                lambda: materialize_machine_for_devices(
                    parsed, raw_for_resize, cand_devices))
            if index > 0:
                cache.model_spec_reuses += 1
            try:
                static = validate_candidate_statically(
                    parsed, cand_p, cand_devices=cand_devices,
                    cand_machine=machine, part=part, phase=phase,
                    context=context, q_tokens=base_q,
                    emit_tokens=base_emit,
                    output_budget=output_budget,
                    max_sequences_per_dp=max_sequences_per_dp)
            except UnmodeledCapabilityError:
                # A core hole is a refused capability, never a rejected
                # or infeasible topology candidate.
                raise
            except (ModelingError, ValueError) as exc:
                cache.static_topology_rejections += 1
                row = static_row(
                    common, reason=str(exc), kind="topology",
                    elapsed_ms=(time.monotonic() - started) * MS_PER_S)
                _screen_row_meta(row, cache, sweep_info)
                write_checkpoint_row(stream, row)
                if progress_callback is not None:
                    progress_callback(row)
                yield row
                return
            check_active_deadline()
            row = _evaluate_validated_sweep_candidate(
                parsed, cache, cand_p, part, common, static, sweep_info, promoted,
                phase=phase, scope=scope, context=context, base_q=base_q, base_emit=base_emit,
                sla_ms=sla_ms, output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp, two_stage=two_stage,
                cand_devices=cand_devices, ranks=ranks, cand_id=cand_id, started=started)
        _screen_row_meta(row, cache, sweep_info)
        write_checkpoint_row(stream, row)
        if progress_callback is not None:
            progress_callback(row)
        yield row
    except SimulationDeadlineExceeded:
        if (deadline_monotonic is not None
                and time.monotonic() >= deadline_monotonic):
            raise
        if candidate_timeout_s is None:
            raise
        elapsed = time.monotonic() - started
        row = timeout_row(common, elapsed_s=elapsed,
                          candidate_timeout_s=candidate_timeout_s)
        _screen_row_meta(row, cache, sweep_info)
        write_checkpoint_row(stream, row)
        if progress_callback is not None:
            progress_callback(row)
        yield row
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        row = static_row(
            common, reason=str(exc), kind="topology",
            elapsed_ms=(time.monotonic() - started) * MS_PER_S)
        row["evaluation_stage"] = FULL_STAGE
        _screen_row_meta(row, cache, sweep_info)
        write_checkpoint_row(stream, row)
        if progress_callback is not None:
            progress_callback(row)
        yield row
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _run_pareto_finalists(
    parsed: CaseSpec, cache: SweepEvaluationCache, promoted: Sequence[SweepFinalist], sweep_info: SweepRow, *,
    phase: str, scope: str, context: int, base_q: int, base_emit: float, sla_ms: float,
    output_budget: int, max_sequences_per_dp: int, isolate_workers: bool, candidate_timeout_s: float | None,
    deadline_monotonic: float | None, stream: BinaryIO | None, progress_callback: _SweepProgress | None,
) -> Iterator[SweepRow]:
    _b1_pareto([item.row for item in promoted if item.row["b1_screen_eligible"]])
    for finalist in promoted:
        item = finalist.row
        if not item.get("b1_pareto_optimal"):
            continue
        common = {key: item[key] for key in
                  (CANDIDATE_ID_KEY, "parallel", "parallel_spec",
                   "num_devices", "ranks_per_node")}
        started = time.monotonic()
        token = set_deadline(candidate_timeout_s, deadline_monotonic)
        try:
            cand_p = ParallelSpec.from_mapping(normalize_json_object(item["parallel_spec"]))
            if isolate_workers and candidate_timeout_s is not None:
                row = _isolated_row(
                    parsed, cand_p, _sweep_integer(item["num_devices"]),
                    finalist.part, common, phase, scope,
                    context, base_q, base_emit, sla_ms,
                    output_budget, max_sequences_per_dp,
                    stage=STAGE_FULL, timeout_s=candidate_timeout_s,
                    deadline_monotonic=deadline_monotonic, admission_mode=cache.admission_mode)
            else:
                if finalist.candidate is None:
                    raise ModelingError("sweep_finalist_missing_candidate")
                row = full_row(
                    parsed, finalist.candidate, cand_p,
                    common=common, phase=phase,
                    scope=scope, context=context, q_tokens=base_q,
                    emit_tokens=base_emit, sla_ms=sla_ms,
                    output_budget=output_budget,
                    max_sequences_per_dp=max_sequences_per_dp,
                    b_vram_max=_sweep_integer(item["b_vram_max"]),
                    static=finalist_capacity(item),
                    screening=True, evaluate_step=cache.screen_step, admission_mode=cache.admission_mode)
        except SimulationDeadlineExceeded:
            if (deadline_monotonic is not None
                    and time.monotonic() >= deadline_monotonic):
                raise
            if candidate_timeout_s is None:
                raise
            row = timeout_row(
                common, elapsed_s=time.monotonic() - started,
                candidate_timeout_s=candidate_timeout_s)
        except (ModelingError, ValueError) as exc:
            row = static_row(common, reason=str(exc), kind="topology",
                             elapsed_ms=(time.monotonic() - started) * MS_PER_S)
            row.update(
                status="failed", error=str(exc), evaluation_stage=FULL_STAGE,
                evaluation_boundary="candidate_full_evaluation_failed",
                feasibility_status="evaluation_failed",
                search={"method": "full_evaluation", "evaluated_candidates": [], "b_sla_is_proven_max": False},
            )
            if isinstance(exc, UnmodeledCapabilityError):
                row["capability_gap"] = plain_json_object(exc.to_dict())
        finally:
            ACTIVE_DEADLINE_MONO.reset(token)
        _screen_row_meta(row, cache, sweep_info)
        write_checkpoint_row(stream, row)
        if progress_callback is not None:
            progress_callback(row)
        yield row


def _sweep_one_device_count(
    parsed: CaseSpec, cache: SweepEvaluationCache, *, devices: int,
    candidates: Sequence[Mapping[str, JsonTree]] | None, sla_ms: float, context: int,
    phase: str, scope: str, output_budget: int, max_sequences_per_dp: int,
    allow_dp: bool, allow_ep: bool, allow_pp: bool, allow_pcp: bool, allow_dcp: bool,
    candidate_tps: Sequence[int] | None, ep_candidates: Sequence[int] | None,
    pp_candidates: Sequence[int] | None, pcp_candidates: Sequence[int] | None, dcp_candidates: Sequence[int] | None,
    lock_parallel: bool, fixed_parallel: Mapping[str, int] | None, two_stage: bool,
    candidate_timeout_s: float | None, deadline_monotonic: float | None, output_jsonl: str | Path | None,
    resume: bool, progress_callback: _SweepProgress | None, base_q: int, base_emit: float,
    locked_plan: _LockedPlan | None, pinned_devices: bool, finalist_top_k: int | None = None,
    isolate_workers: bool = False, jobs: int | str = 1, finalist_sink: list[SweepFinalist] | None = None,
    raw_case: _SweepCase | None = None,
) -> Iterator[SweepRow]:
    path = Path(output_jsonl) if output_jsonl is not None else None
    checkpoint, screen_checkpoint = (
        _load_checkpoint_stages(path) if (resume and path is not None) else ({}, {})
    )
    stream = open_checkpoint(path, resume)
    locked = locked_plan
    if lock_parallel:
        _validate_locked_arguments(
            parsed, candidates=candidates, fixed_parallel=fixed_parallel,
            num_devices=devices, candidate_tps=candidate_tps,
            ep_candidates=ep_candidates, pp_candidates=pp_candidates,
            pcp_candidates=pcp_candidates, dcp_candidates=dcp_candidates)
        if locked is None:
            locked = _prepare_locked_plan(
                parsed, sla_ms=sla_ms, context=context, phase=phase,
                scope=scope, tokens_per_seq=base_q,
                output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp, admission_mode=cache.admission_mode)
    cand_list: Sequence[Mapping[str, JsonTree]]
    if locked is not None:
        cand_list = [dict(locked["parallel"].to_dict())]
    else:
        cand_list = enumerate_case_candidates(
            parsed, num_devices=devices, allow_dp=allow_dp, allow_ep=allow_ep,
            allow_pp=allow_pp, allow_pcp=allow_pcp, allow_dcp=allow_dcp,
            candidate_tps=candidate_tps, ep_candidates=ep_candidates,
            pp_candidates=pp_candidates, pcp_candidates=pcp_candidates,
            dcp_candidates=dcp_candidates, explicit=candidates)
    if candidates is not None and allow_dcp and dcp_candidates and locked is None:
        expanded: list[SweepRow] = []
        for candidate in cand_list:
            for degree in dcp_candidates:
                degree = int(degree)
                if degree <= 1:
                    expanded.append(dict(candidate))
                else:
                    expanded.append({**dict(candidate), "cp": degree,
                                     "dcp": degree})
        cand_list = expanded
    if locked is None:
        cand_list = [candidate for candidate in cand_list if topology_context_eligible(
            parsed, _candidate_parallel_spec(candidate))]
    resolved_jobs = resolve_jobs(jobs, task_count=max(1, len(cand_list)))
    promoted: list[SweepFinalist] = []
    try:
        if (resolved_jobs > 1 and locked is None and not two_stage
                and not isolate_workers and candidate_timeout_s is None
                and len(cand_list) > 1):
            yield from _parallel_batch_eval(
                parsed, cache, cand_list=cand_list, devices=devices,
                pinned_devices=pinned_devices, phase=phase, scope=scope,
                context=context, base_q=base_q, base_emit=base_emit,
                output_budget=output_budget, sla_ms=sla_ms,
                max_sequences_per_dp=max_sequences_per_dp,
                allow_dp=allow_dp, allow_ep=allow_ep, allow_pp=allow_pp,
                allow_pcp=allow_pcp, two_stage=two_stage,
                fixed_parallel=fixed_parallel, checkpoint=checkpoint,
                resume=resume, stream=stream,
                progress_callback=progress_callback, workers=resolved_jobs,
                deadline=Deadline.from_monotonic(deadline_monotonic) if deadline_monotonic is not None else None,
                raw_case=raw_case)
            return
        for index, raw_candidate in enumerate(cand_list):
            if (deadline_monotonic is not None
                    and time.monotonic() >= deadline_monotonic):
                raise TimeoutError("sweep_outer_deadline_exceeded")
            cand_p, cand_devices, part, ranks, cand_id, sweep_info = _sweep_candidate_description(
                parsed, raw_candidate, locked, cache=cache, devices=devices, pinned_devices=pinned_devices,
                phase=phase, scope=scope, context=context, base_q=base_q, base_emit=base_emit,
                output_budget=output_budget, sla_ms=sla_ms, max_sequences_per_dp=max_sequences_per_dp,
                lock_parallel=lock_parallel, allow_dp=allow_dp, allow_ep=allow_ep,
                allow_pp=allow_pp, allow_pcp=allow_pcp, two_stage=two_stage,
                fixed_parallel=fixed_parallel, raw_case=raw_case,
            )
            if resume and stream is not None and cand_id in checkpoint and checkpoint[cand_id].stage != STAGE_SCREEN:
                row = read_checkpoint_row(stream, checkpoint[cand_id], candidate_id=cand_id, cache=cache)
                if row is not None:
                    if two_stage and cand_id in screen_checkpoint:
                        screen_row = read_checkpoint_row(stream, screen_checkpoint[cand_id], candidate_id=cand_id, cache=cache)
                        if screen_row is not None:
                            _screen_row_meta(screen_row, cache, sweep_info)
                            if finalist_sink is not None and finalist_top_k is not None:
                                retain_finalist(finalist_sink, SweepFinalist(screen_row), finalist_top_k)
                            yield screen_row
                    _screen_row_meta(row, cache, sweep_info)
                    yield row
                    continue
            yield from _run_sweep_candidate(
                parsed, cache, cand_p, cand_devices, part, ranks, cand_id, sweep_info, promoted,
                locked=locked, index=index, phase=phase, scope=scope, context=context,
                base_q=base_q, base_emit=base_emit, sla_ms=sla_ms, output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp, two_stage=two_stage,
                isolate_workers=isolate_workers, candidate_timeout_s=candidate_timeout_s,
                deadline_monotonic=deadline_monotonic, stream=stream,
                progress_callback=progress_callback, raw_case=raw_case,
            )
        if two_stage and promoted and finalist_sink is not None and finalist_top_k is not None:
            for item in promoted:
                retain_finalist(finalist_sink, item, finalist_top_k)
        elif two_stage and promoted:
            yield from _run_pareto_finalists(
                parsed, cache, promoted, sweep_info, phase=phase, scope=scope, context=context,
                base_q=base_q, base_emit=base_emit, sla_ms=sla_ms, output_budget=output_budget,
                max_sequences_per_dp=max_sequences_per_dp, isolate_workers=isolate_workers,
                candidate_timeout_s=candidate_timeout_s, deadline_monotonic=deadline_monotonic,
                stream=stream, progress_callback=progress_callback,
            )
    finally:
        if stream is not None:
            stream.close()


def num_devices_grid_hint(raw: Mapping[str, JsonTree]) -> bool:
    return "num_devices" in raw


def reconstruct_sweep_summary(rows: Iterable[Mapping[str, JsonTree]]) -> _PlainRow:
    """Reconstruct the exact aggregate report from streamed/checkpoint rows."""
    compacted: dict[str, SweepRow] = {}
    screened_b1: dict[str, SweepRow] = {}
    order: list[str] = []
    screened_order: list[str] = []
    sweep_info: Mapping[str, JsonTree] = {}
    latest_info: Mapping[str, JsonTree] = {}
    for raw in rows:
        row = dict(raw)
        info = row.get("sweep_meta")
        if isinstance(info, Mapping):
            if not sweep_info:
                sweep_info = info
            latest_info = info
        candidate_id = resume_key(row)
        if not candidate_id:
            candidate_id = f"row{len(order)}"
            row[CANDIDATE_ID_KEY] = candidate_id
        if candidate_id not in compacted:
            order.append(candidate_id)
        if row.get("evaluation_stage") == B1_STAGE:
            if candidate_id not in screened_b1:
                screened_order.append(candidate_id)
            screened_b1[candidate_id] = dict(row)
        compacted[candidate_id] = row
    final_rows = []
    for candidate_id in order:
        row = dict(compacted[candidate_id])
        row.pop("sweep_meta", None)
        row.setdefault("elapsed_ms", None)
        final_rows.append(row)
    pareto = compute_pareto_frontier(final_rows)
    two_stage = bool(sweep_info.get("two_stage", False))
    b1_rows = []
    for candidate_id in screened_order:
        b1_row = dict(screened_b1[candidate_id])
        b1_row.pop("sweep_meta", None)
        b1_row.setdefault("elapsed_ms", None)
        b1_rows.append(b1_row)
    b1_front = _b1_pareto([row for row in b1_rows if row.get("b1_screen_eligible")]) if two_stage else []
    static_rejected = sum(1 for row in final_rows
                          if row.get("evaluation_stage") == STATIC_STAGE)
    promoted = sum(1 for row in final_rows
                   if row.get("evaluation_stage") == FULL_STAGE)
    b1_evaluated = (
        len(b1_rows) if b1_rows
        else sum(1 for row in final_rows
                 if row.get("evaluation_stage") == B1_STAGE) + promoted
    )
    b1_rejected = sum(1 for row in b1_rows
                      if row.get("b1_sla_pass") is False)
    locked = any(row.get("evaluation_stage") == LOCKED_STAGE
                 for row in final_rows)
    report = _sweep_report(
        final_rows, num_devices=_sweep_integer(sweep_info.get("num_devices") or 0),
        sla_ms=_sweep_number(sweep_info.get("sla_ms") or 0.0),
        context=_sweep_integer(sweep_info.get("context") or 0),
        phase=str(sweep_info.get("phase", "decode")),
        scope=str(sweep_info.get("scope", "body")),
        allow_dp=bool(sweep_info.get("allow_dp", True)),
        allow_ep=bool(sweep_info.get("allow_ep", True)),
        allow_pp=bool(sweep_info.get("allow_pp", False)),
        allow_pcp=bool(sweep_info.get("allow_pcp", False)),
        locked=True if locked else None,
        parallel_signature=str(sweep_info.get("parallel_signature", "")))
    report["pareto_frontier"] = pareto
    stats = latest_info.get("cache_stats")
    if isinstance(stats, Mapping) and stats:
        report["cache_stats"] = dict(stats)
    if two_stage:
        report["b1_pareto_frontier"] = b1_front
        report["screening_summary"] = {
            "two_stage": True, "total_candidates": len(final_rows),
            "static_rejected": static_rejected, "b1_evaluated": b1_evaluated,
            "b1_sla_rejected": b1_rejected,
            "promoted_to_full_sla": promoted,
        }
    return _plain_sweep_row(report)


def _sweep_report(
    rows: list[SweepRow], *, num_devices: int, sla_ms: float, context: int, phase: str, scope: str,
    allow_dp: bool, allow_ep: bool, allow_pp: bool, allow_pcp: bool, locked: bool | None = None,
    parallel_signature: str = "",
) -> SweepRow:
    domain: SweepRow = {
        "num_devices": num_devices, "allow_dp": allow_dp, "allow_ep": allow_ep,
        "allow_pp": allow_pp, "allow_pcp": allow_pcp, "candidate_count": len(rows),
    }
    return {
        "schema": "mindie-sim.topology-sweep/1",
        "num_devices": int(num_devices), "sla_ms": float(sla_ms),
        "context": int(context), "phase": phase, "scope": scope,
        "search_domain": domain, "candidates": rows,
        "pareto_frontier": compute_pareto_frontier(rows),
        "plan_selection": ("fixed_parallel" if locked is not None
                           else "reselected_parallel_per_candidate"),
        "program_selection": "fixed" if locked is not None else "reselected",
        "program_selection_basis": (
            "retained_baseline_prepared_plan_reused" if locked is not None
            else "reselected_per_candidate"),
        "parallel_signature": parallel_signature,
        "changed_hardware_fields": (),
        "comparison_boundary": (
            "each_row_is_one_hardware_variant_with_retained_parallel_batch_and_plan"
            if locked is not None else
            "each_row_is_one_complete_candidate_no_cross_candidate_metric_stitching"),
        "pareto": {
            "basis": "exact_multi_objective_dominance_on_single_candidate_metrics",
            "frontier_is_selected_candidates_not_a_global_optimum_proof": True,
        },
    }


def sweep_topologies(case: _SweepCase, **kwargs: Unpack[_SweepReportOptions]) -> _PlainRow:
    """Evaluate a bounded candidate set and return the reconstructed report."""
    rows: Iterator[_PlainRow] = sweep_topologies_iter(case, **kwargs)
    return reconstruct_sweep_summary(rows)


solve_hardware_sla_throughput = solve_sla_sizing


sweep_topology_grid_iter = sweep_topologies_iter
sweep_topology_grid = sweep_topologies
