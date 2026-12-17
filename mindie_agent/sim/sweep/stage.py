# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded stage execution, checkpointing, locked search and killable sweep worker.

[Role] Own stage-1/stage-2 candidate execution, JSONL checkpointing, locked-axis
  search, and killable subprocess candidate evaluation for topology sweeps.
[Invariants] Every candidate row is complete or carries an explicit error/timeout;
  checkpoint replay preserves exact stage ordering and determinism.
[Timeouts & Locks] Honors per-candidate and stage deadlines via killable child workers.
[Side-Effect Policy] Writes checkpoints only to caller-supplied paths."""
from __future__ import annotations

import os
import pickle
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import BinaryIO, Literal, Protocol, TypedDict

from mindie_agent.contracts.ir.spine import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.schema.common import (
    ModelingError,
    SimulationDeadlineExceeded,
    UnmodeledCapabilityError,
)
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    decode_json_object,
    encode_json,
    normalize_json_object,
    plain_json_object,
    wire_number,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from mindie_agent.sim.schema.step import Scope, StepRequest
from mindie_agent.sim.sweep.engine import (
    B1_STAGE,
    BASELINE_SCENARIO,
    CANDIDATE_ID_KEY,
    FULL_STAGE,
    LOCKED_STAGE,
    CandidateCapacity,
    LockedPlanIdentity,
    SweepEvaluationCache,
    SweepProbe,
    SweepRow,
    SweepScope,
    _sweep_integer,
    finalist_rank_key,
    parallel_report,
    resume_key,
    select_finalists,
    set_deadline,
    static_row,
    timeout_row,
)
from mindie_agent.sim.sweep.mapreduce import install_parent_death_watchdog
from mindie_agent.sim.sweep.wire import SweepFields

Memory = CanonicalOriginSpine.Memory
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
capacity_window = CanonicalOriginSpine.capacity_window

MAX_CHECKPOINT_ROW_BYTES = 4 * 1024 * 1024
CHECKPOINT_INDEX_LIMIT = 100000


class SearchStage(StrEnum):
    SCREEN = "screen"
    FULL = "full"


STAGE_SCREEN = SearchStage.SCREEN
STAGE_FULL = SearchStage.FULL


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    """One committed row position and the evaluation stage it records."""

    offset: int
    stage: SearchStage


def _stage_of(row: Mapping[str, JsonTree]) -> SearchStage:
    if "search_stage" in row:
        return SearchStage(str(row["search_stage"]))
    if "evaluation_stage" in row and row["evaluation_stage"] == B1_STAGE:
        return STAGE_SCREEN
    return STAGE_FULL


def checkpoint_stage_index(stream: BinaryIO | None) -> tuple[dict[str, CheckpointRef], dict[str, CheckpointRef]]:
    """Index committed latest rows and screen rows separately, truncating torn tails."""
    latest: dict[str, CheckpointRef] = {}
    screens: dict[str, CheckpointRef] = {}
    while stream is not None:
        offset = stream.tell()
        line = stream.readline(MAX_CHECKPOINT_ROW_BYTES)
        if not line:
            break
        if not line.endswith(b"\n"):
            if len(line) == MAX_CHECKPOINT_ROW_BYTES:
                raise ValueError("checkpoint_row_too_large")
            stream.seek(offset)
            stream.truncate()
            break
        if not line.strip():
            continue
        row = _decode_checkpoint_row(line)
        cid = resume_key(row)
        if not cid:
            raise ValueError("invalid_sweep_checkpoint_row")
        stage = _stage_of(row)
        ref = CheckpointRef(offset, stage)
        latest[cid] = ref
        if stage == STAGE_SCREEN:
            screens[cid] = ref
        if len(latest) > CHECKPOINT_INDEX_LIMIT:
            raise ValueError("checkpoint_index_limit_exceeded")
    return latest, screens


def checkpoint_index(stream: BinaryIO | None) -> dict[str, CheckpointRef]:
    """Index complete lines and truncate one incomplete trailing line."""
    return checkpoint_stage_index(stream)[0]


def _decode_checkpoint_row(line: bytes) -> SweepRow:
    try:
        return dict(plain_json_object(decode_json_object(line.decode("utf-8"))))
    except ValueError as exc:
        raise ValueError("invalid_sweep_checkpoint_row") from exc


def read_checkpoint_row(
    stream: BinaryIO, ref: CheckpointRef, *, candidate_id: str, cache: SweepEvaluationCache,
) -> SweepRow | None:
    """Read an indexed row only if it matches the current workload and admission."""
    stream.seek(ref.offset)
    row = _decode_checkpoint_row(stream.readline(MAX_CHECKPOINT_ROW_BYTES))
    fields = SweepFields(normalize_json_object(row), "checkpoint")
    if (fields.text(CANDIDATE_ID_KEY) != candidate_id
            or fields.text("admission_mode") != cache.admission_mode.value
            or fields.text("ledger_sha256") != cache.ledger_sha256
            or cache.ledger_sha256 != load_five_tuple_ledger().ledger_sha256):
        return None
    row["resumed_from_checkpoint"] = True
    row.setdefault("elapsed_ms", None)
    return row


def write_checkpoint_row(stream: BinaryIO | None, row: Mapping[str, JsonTree]) -> CheckpointRef:
    """Append one compact row and return its committed position."""
    if stream is None:
        return CheckpointRef(0, _stage_of(dict(row)))
    payload = (encode_json(normalize_json_object(row)) + "\n").encode("utf-8")
    if len(payload) >= MAX_CHECKPOINT_ROW_BYTES:
        raise ValueError("checkpoint_row_too_large")
    stream.seek(0, os.SEEK_END)
    offset = stream.tell()
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
    return CheckpointRef(offset, _stage_of(dict(row)))


def open_checkpoint(path: Path | None, resume: bool) -> BinaryIO | None:
    """Open a checkpoint for index/append, repairing only on resume."""
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a+b" if resume else "w+b")




MS_PER_S = 1000.0


US_PER_MS = 1000.0
LOCKED_PLAN_ID_HEX_LEN = 16


class _LockedGeometry(TypedDict):
    phase: Literal["decode", "prefill"]
    tokens: int
    context: int
    sequences: int
    scope: Scope


class _PreparedLockedPlan(TypedDict):
    geometry: _LockedGeometry
    physical: PhysicalKernelPlan
    request: StepRequest


class _LockedPlan(LockedPlanIdentity):
    parallel: ParallelSpec
    pp_layer_partition: tuple[int, ...]
    tokens: int
    emitted: float
    plan: _PreparedLockedPlan
    baseline_status: str


def locked_plan_identity(plan: _PreparedLockedPlan) -> str:
    physical = plan["physical"]
    CanonicalOriginSpine.reject_diagnostic_input(physical)
    return physical.physical_plan_sha256[:LOCKED_PLAN_ID_HEX_LEN]


def _evaluate_sweep_step(
    case: CaseSpec, request: StepRequest, *, admission_mode: SimulationAdmissionMode,
) -> EvaluatedOriginReceipt:
    request = replace(request, admission_mode=admission_mode)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    return spine.evaluate_admitted_step_plan(request, plan)


def prepare_locked_plan(parsed: CaseSpec, *, sla_ms: float, context: int,
                        phase: str, scope: str,
                        tokens_per_seq: int | None, output_budget: int,
                        max_sequences_per_dp: int,
                        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING) -> _LockedPlan:
    result = CanonicalOriginSpine.solve_sla_sizing(
        parsed, sla_ms=sla_ms, context=context, phase=phase, scope=scope,
        tokens_per_seq=tokens_per_seq, output_budget=output_budget,
        max_sequences_per_dp=max_sequences_per_dp, scenarios=BASELINE_SCENARIO,
        evaluate_step=partial(_evaluate_sweep_step, admission_mode=admission_mode))
    scenario = result["scenarios"][0]
    if scenario["feasible_candidate"] is None:
        raise ModelingError(f"lock_parallel_baseline_infeasible:{scenario['feasibility_status']}")
    candidate = normalize_json_object(scenario["feasible_candidate"], path="feasible_candidate")
    try:
        selected_phase, selected_scope = Phase(phase), SweepScope(scope)
    except ValueError as exc:
        raise ValueError(f"locked_plan_invalid_phase_or_scope:{phase}:{scope}") from exc
    batch, tokens = candidate["b"], result["tokens_per_seq"]
    if not isinstance(batch, int):
        raise ModelingError("lock_parallel_baseline_batch_invalid")
    geometry: _LockedGeometry = {
        "phase": "prefill" if selected_phase is Phase.PREFILL else "decode",
        "tokens": tokens, "context": context, "sequences": batch,
        "scope": "model" if selected_scope is SweepScope.MODEL else "body",
    }
    request = StepRequest(**geometry, admission_mode=admission_mode)
    spine = CanonicalOriginSpine(parsed)
    environment = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=environment)
    physical = spine.compile_physical_plan(invocation.program, invocation)
    plan: _PreparedLockedPlan = {"geometry": geometry, "physical": physical, "request": request}
    return {
        "parallel": parsed.runtime.parallel,
        "pp_layer_partition": tuple(parsed.runtime.pp_layer_partition.value_or(())),
        "b": batch, "tokens": tokens,
        "emitted": result["emitted_tokens_per_seq"], "plan": plan,
        "plan_identity": locked_plan_identity(plan),
        "baseline_status": str(scenario["feasibility_status"]),
    }


def validate_locked_arguments(
    parsed: CaseSpec, *, candidates: Sequence[Mapping[str, JsonTree]] | None,
    fixed_parallel: Mapping[str, int] | None, num_devices: int | None,
    candidate_tps: Sequence[int] | None, ep_candidates: Sequence[int] | None,
    pp_candidates: Sequence[int] | None, pcp_candidates: Sequence[int] | None,
    dcp_candidates: Sequence[int] | None = None,
) -> None:
    base = parsed.runtime.parallel
    if fixed_parallel is not None and ParallelSpec.from_mapping(fixed_parallel) != base:
        raise ModelingError("lock_parallel_fixed_parallel_conflicts_with_baseline")
    if candidates is not None and (len(candidates) != 1 or
            ParallelSpec.from_mapping(normalize_json_object(candidates[0])) != base):
        raise ModelingError("lock_parallel_candidates_conflicts_with_baseline")
    devices = (num_devices if num_devices is not None
               else len(parsed.machine.dies))
    if devices != base.world_size:
        raise ModelingError(
            f"lock_parallel_num_devices_conflicts_with_baseline:{num_devices}")
    for name, value, domain in (("tp", base.tp, candidate_tps),
                                ("ep", base.ep, ep_candidates),
                                ("pp", base.pp, pp_candidates),
                                ("pcp", base.pcp, pcp_candidates),
                                ("dcp", base.dcp, dcp_candidates)):
        if domain is not None and value not in {int(item) for item in domain}:
            raise ModelingError(
                f"lock_parallel_{name}_candidates_conflict_with_baseline:{value}")


def locked_row(cand_case: CaseSpec, locked: _LockedPlan, *,
               sla_ms: float, output_budget: int, devices: int,
               ranks_per_node: int) -> SweepRow:
    prepared = locked["plan"]
    geometry, baseline = prepared["geometry"], prepared["physical"]
    spec, batch = locked["parallel"], locked["b"]
    spine = CanonicalOriginSpine(cand_case)
    if locked["plan_identity"] != locked_plan_identity(prepared):
        raise ModelingError("sweep_locked_plan_identity_mismatch")
    receipt = spine.evaluate_admitted_step_plan(prepared["request"], spine.bind_machine(baseline))
    summary = receipt.summary
    step = summary.step_span_us / US_PER_MS
    window = capacity_window(
        cand_case, phase=geometry["phase"], context=geometry["context"],
        tokens_per_seq=geometry["tokens"], sequences=batch,
        output_budget=output_budget, emitted_tokens_per_seq=locked["emitted"],
    )
    b_vram = CanonicalOriginSpine.vram_max_sequences_per_dp(
        cand_case, phase=geometry["phase"], context=geometry["context"],
        tokens_per_seq=geometry["tokens"], output_budget=output_budget,
        emitted_tokens_per_seq=locked["emitted"],
    )
    sla_ok = step <= sla_ms
    lifecycle_fits = True
    if geometry["phase"] == Phase.PREFILL.value:
        decode_q, decode_emit = _resolve_speculative_tokens(
            cand_case, output_budget=output_budget, tokens_per_seq=None,
            emitted_tokens_per_seq=None, phase="decode")
        lifecycle_win = capacity_window(
            cand_case, phase="decode",
            context=int(geometry["context"]) + int(geometry["tokens"]),
            tokens_per_seq=decode_q, sequences=batch,
            output_budget=output_budget, emitted_tokens_per_seq=decode_emit)
        lifecycle_fits = bool(lifecycle_win["fits"])
    vram_ok = batch <= b_vram and receipt.memory.fits_hbm and window["fits"] and lifecycle_fits
    feasible = bool(sla_ok and vram_ok)
    fleet_dp = spec.dp * spec.external_dp
    tps = ((batch * fleet_dp * float(locked["emitted"]) * MS_PER_S / step)
           if feasible and step > 0.0 else 0.0)
    probe = max(1, int(geometry["context"]))
    memory = Memory(cand_case, workspace_tokens=1)
    candidate: SweepRow = {
        "b": batch, "step_ms": step, "feasible": feasible,
        "source": "retained_baseline_plan", "input_boundary": {
            "phase": geometry["phase"], "tokens": geometry["tokens"], "context": geometry["context"],
            "sequences": geometry["sequences"], "scope": geometry["scope"], "output_budget": output_budget,
            "emitted_tokens_per_seq": locked["emitted"]},
        "plan": {"kind": "prepared_fixed_plan",
                 "identity": locked["plan_identity"],
                 "selection": "baseline_case"},
    }
    return {
        "parallel": {"dp": spec.dp, "tp": spec.tp, "ep": spec.ep, "pp": spec.pp, "pcp": spec.pcp},
        "parallel_spec": parallel_report(spec),
        "pp_layer_partition": list(locked["pp_layer_partition"]),
        "status": ("feasible" if feasible
                   else "sla_or_vram_exceeded_at_retained_batch"),
        "feasible": feasible, "plan_mode": "fixed_parallel",
        "evaluation_stage": LOCKED_STAGE, "is_screening_estimate": False,
        "evaluation_boundary":
            "complete_prepared_plan_at_retained_parallel_and_batch",
        "reason": None if feasible else (
            "retained_batch_sla_exceeded" if not sla_ok
            else "retained_batch_vram_exceeded"),
        "rejection_reason": None if feasible else (
            "retained_batch_sla_exceeded" if not sla_ok
            else "retained_batch_vram_exceeded"),
        "num_devices": int(devices), "ranks_per_node": int(ranks_per_node),
        "weight_bytes_per_die": float(max(memory.weights)),
        "kv_bytes_per_token_per_die": float(
            max(memory.cache_bytes(probe, padded=False)) / probe),
        "b_sla": batch if sla_ok else 0,
        "b_sla_lower_bound": batch if sla_ok else 0,
        "b_sla_is_proven_max": False, "b_vram_max": b_vram,
        "b_feasible": batch if feasible else 0,
        "b_retained": batch, "b_evaluated": batch,
        "batch_geometry": {"b": batch, "context": int(geometry["context"]),
                           "tokens": int(geometry["tokens"]),
                           "scope": geometry["scope"],
                           "selection": "retained_baseline_batch"},
        "step_ms_at_b1": None, "step_ms_at_retained_b": step,
        "tps_at_b1": None,
        "latency_candidate": candidate if sla_ok else None,
        "feasible_candidate": candidate if feasible else None,
        "feasibility_status": ("feasible_retained_batch" if feasible
                               else "retained_batch_infeasible"),
        "search": {"method": "retained_baseline_batch_no_reselection",
                   "b_sla_is_proven_max": False,
                   "evaluated_candidates": [batch]},
        "total_feasible_concurrency": (batch if feasible else 0) * fleet_dp,
        "step_ms_feasible": step if feasible else None,
        "tps_feasible": tps, "tps_per_die": tps / float(devices),
        "network_mbu": summary.mbu,
        "network_cube_mfu": summary.mfu,
        "network_vec_mfu": summary.vec_mfu,
        "network_link_util": summary.link_util,
        "plan_identity": locked["plan_identity"],
        "metric_provenance":
            "one_prepared_baseline_plan_and_batch_geometry_per_hardware_variant",
    }





WORKER_MODULE = 'mindie_agent.sim.sweep.stage'
EMPTY_BUDGET_S = 0.0
MAX_DIAGNOSTIC_BYTES = 2048


class _IsolatedJob(TypedDict):
    _case: CaseSpec
    _raw_case: CaseSpec | Mapping[str, JsonTree] | None
    parallel_spec: JsonObject
    num_devices: int
    part: tuple[int, ...]
    common: SweepRow
    probe: SweepProbe


def _evaluate(
    job: _IsolatedJob, stage: str, admission_mode: SimulationAdmissionMode,
) -> SweepRow:
    from mindie_agent.sim.sweep.engine import (
        b1_screen,
        full_row,
        static_row,
        validate_candidate_statically,
    )
    from mindie_agent.sim.sweep.resize import materialize_machine_for_devices

    started = time.monotonic()
    base = job["_case"]
    common = dict(job["common"])
    probe = job["probe"]
    devices = int(job["num_devices"])
    part = tuple(job["part"] or ())
    parallel = ParallelSpec.from_mapping(job["parallel_spec"])
    source = job["_raw_case"]
    CanonicalOriginSpine.reject_diagnostic_input(base, source)
    raw_case = base if source is None else source
    machine = materialize_machine_for_devices(base, raw_case, devices)
    try:
        static = validate_candidate_statically(
            base, parallel, cand_devices=devices, cand_machine=machine,
            part=part, phase=probe["phase"], context=probe["context"],
            q_tokens=probe["q_tokens"], emit_tokens=probe["emit_tokens"],
            output_budget=probe["output_budget"],
            max_sequences_per_dp=probe["max_sequences_per_dp"])
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        return static_row(common, reason=str(exc), kind="topology",
                          elapsed_ms=(time.monotonic() - started) * MS_PER_S)
    if not static["ok"]:
        return static_row(common, reason=str(static["reason"]),
                          kind=str(static["kind"]),
                          elapsed_ms=(time.monotonic() - started) * MS_PER_S)
    evaluate = b1_screen if stage == STAGE_SCREEN else full_row
    return evaluate(
        base, static["case"], parallel, common=common,
        phase=probe["phase"], scope=probe["scope"],
        context=probe["context"], q_tokens=probe["q_tokens"],
        emit_tokens=probe["emit_tokens"], sla_ms=probe["sla_ms"],
        output_budget=probe["output_budget"],
        max_sequences_per_dp=probe["max_sequences_per_dp"],
        b_vram_max=static["b_vram_max_joint"], static=static, admission_mode=admission_mode,
    )


def evaluate_sweep_job(
    job: _IsolatedJob, stage: str, budget_s: float | None, *,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> SweepRow:
    """Run one candidate in a killable child process."""
    if budget_s is not None and budget_s <= EMPTY_BUDGET_S:
        raise SimulationDeadlineExceeded("candidate_timeout")
    payload = pickle.dumps((dict(job), stage, admission_mode))
    timeout = threading.TIMEOUT_MAX / 2 if budget_s is None else budget_s
    outcome = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", WORKER_MODULE),
        deadline=Deadline.from_timeout(timeout, cleanup_grace_s=0),
        env_overrides=(("MINDIE_PARENT_PID", str(os.getpid())),),
        stdin_bytes=payload,
        max_capture_bytes=MAX_CHECKPOINT_ROW_BYTES,
    ))
    if outcome.timed_out:
        raise SimulationDeadlineExceeded("candidate_timeout")
    if outcome.exit_code != 0:
        detail = outcome.stderr[-MAX_DIAGNOSTIC_BYTES:].decode("utf-8", "replace")
        raise ModelingError(f"candidate_worker_exit:{outcome.exit_code}:{detail}".rstrip(":"))
    if outcome.stdout_truncated or outcome.output_errors:
        raise ModelingError("candidate_worker_incomplete_output")
    reply: tuple[Literal[True], SweepRow] | tuple[Literal[False], Exception] = pickle.loads(outcome.stdout)
    if reply[0]:
        return reply[1]
    raise reply[1]


def main() -> None:
    """Worker entry point: one request in, one reply out."""
    install_parent_death_watchdog(int(os.getenv("MINDIE_PARENT_PID", "0")) or os.getppid())
    stdin: BinaryIO = sys.stdin.buffer
    stdout: BinaryIO = sys.stdout.buffer
    request: tuple[_IsolatedJob, str, SimulationAdmissionMode] = pickle.load(stdin)
    job, stage, mode = request
    reply: tuple[Literal[True], SweepRow] | tuple[Literal[False], Exception]
    try:
        reply = (True, _evaluate(job, stage, mode))
    except Exception as exc:
        reply = (False, exc)
    pickle.dump(reply, stdout)
    stdout.flush()





FINALIST_COMMON_KEYS = (
    CANDIDATE_ID_KEY, "parallel", "parallel_spec", "num_devices",
    "ranks_per_node", "kv_cache_replicated_tp",
    "kv_cache_replication_factor", "canonical_kv_sharding",
)


@dataclass(frozen=True, slots=True)
class SweepFinalist:
    row: SweepRow
    parsed: CaseSpec | None = None
    candidate: CaseSpec | None = None
    part: tuple[int, ...] = field(default_factory=tuple)
    raw_case: CaseSpec | Mapping[str, JsonTree] | None = None
    sweep_info: Mapping[str, JsonTree] | None = None

    def rank_key(self) -> tuple[int, float, float, str]:
        return finalist_rank_key(self.row)


def retain_finalist(sink: list[SweepFinalist], item: SweepFinalist, top_k: int) -> None:
    """Keep the best screened candidates, independent of visit order."""
    if "step_ms_at_b1" in item.row and item.row["step_ms_at_b1"] is not None:
        sink.append(item)
        sink.sort(key=SweepFinalist.rank_key)
        del sink[top_k:]


def pareto_screen(rows: list[SweepRow]) -> list[SweepRow]:
    """Apply the finalist ranking with every screened candidate retained."""
    finalists = select_finalists(rows, len(rows))
    for row in finalists:
        row["b1_pareto_optimal"] = True
    return finalists


def screen_row_meta(row: SweepRow, cache: SweepEvaluationCache,
                    sweep_info: Mapping[str, JsonTree]) -> SweepRow:
    """Attach the sweep metadata and derived-hardware fields to one row."""
    if "derived_row_fields" in sweep_info:
        fields = normalize_json_object(sweep_info["derived_row_fields"], path="derived_row_fields")
        row.update(plain_json_object(fields))
    context = {key: value for key, value in sweep_info.items() if key != "derived_row_fields"}
    context["cache_stats"] = cache.stats()
    row["sweep_meta"] = context
    row["admission_mode"] = cache.admission_mode.value
    row["ledger_sha256"] = cache.ledger_sha256
    return row


def isolated_row(
    parsed: CaseSpec, cand_p: ParallelSpec, cand_devices: int, part: Sequence[int] | None,
    common: Mapping[str, JsonTree], phase: str, scope: str, context: int, q_tokens: int,
    emit_tokens: float, sla_ms: float, output_budget: int, max_sequences_per_dp: int,
    *, stage: str, timeout_s: float, deadline_monotonic: float | None,
    raw_case: CaseSpec | Mapping[str, JsonTree] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> SweepRow:
    """Evaluate one candidate behind a killable process boundary."""
    budgets = [float(timeout_s)]
    if deadline_monotonic is not None:
        budgets.append(max(0.0, float(deadline_monotonic) - time.monotonic()))
    job: _IsolatedJob = {
        "_case": parsed,
        "_raw_case": raw_case,
        "parallel_spec": cand_p.to_dict(),
        "num_devices": int(cand_devices),
        "part": tuple(part or ()),
        "common": dict(common),
        "probe": {
            "phase": phase, "scope": scope, "context": int(context),
            "q_tokens": int(q_tokens), "emit_tokens": float(emit_tokens),
            "sla_ms": float(sla_ms), "output_budget": int(output_budget),
            "max_sequences_per_dp": int(max_sequences_per_dp),
        },
    }
    return evaluate_sweep_job(job, stage, min(budgets), admission_mode=admission_mode)


class _FullRowEvaluator(Protocol):
    def __call__(
        self, parsed: CaseSpec, cand_case: CaseSpec, cand_p: ParallelSpec, *,
        common: Mapping[str, JsonTree], phase: str, scope: str, context: int, q_tokens: int,
        emit_tokens: float, sla_ms: float, output_budget: int, max_sequences_per_dp: int,
        b_vram_max: int, static: CandidateCapacity, screening: bool, admission_mode: SimulationAdmissionMode,
    ) -> SweepRow: ...


def finalist_capacity(row: SweepRow) -> CandidateCapacity:
    fields = SweepFields(normalize_json_object(row), "finalist")
    weight = fields.optional("weight_bytes_per_die", wire_number)
    kv_bytes = fields.optional("kv_bytes_per_token_per_die", wire_number)
    return {
        "weight_bytes": weight.value if weight.present else None,
        "kv_bytes_per_token": kv_bytes.value if kv_bytes.present else None,
    }


def evaluate_finalists(
    items: Sequence[SweepFinalist], *, finalist_top_k: int, cache: SweepEvaluationCache,
    stream: BinaryIO | None, full_row_fn: _FullRowEvaluator,
    progress_callback: Callable[[SweepRow], None] | None, isolate_workers: bool,
    candidate_timeout_s: float | None, deadline_monotonic: float | None,
    phase: str, scope: str, context: int, q_tokens: int, emit_tokens: float, sla_ms: float,
    output_budget: int, max_sequences_per_dp: int,
) -> Iterator[SweepRow]:
    """Evaluate the retained finalists and stream their complete rows."""
    for item in sorted(items, key=SweepFinalist.rank_key)[:finalist_top_k]:
        if item.parsed is None:
            continue
        screen = item.row
        common = {key: screen[key] for key in FINALIST_COMMON_KEYS if key in screen}
        cand_p = ParallelSpec.from_mapping(normalize_json_object(screen["parallel_spec"]))
        sweep_info = item.sweep_info or {}
        started = time.monotonic()
        token = set_deadline(candidate_timeout_s, deadline_monotonic)
        try:
            if isolate_workers and candidate_timeout_s is not None:
                row = isolated_row(
                    item.parsed, cand_p, _sweep_integer(screen["num_devices"]),
                    item.part, common, phase, scope, context,
                    q_tokens, emit_tokens, sla_ms, output_budget,
                    max_sequences_per_dp, stage=STAGE_FULL,
                    timeout_s=candidate_timeout_s,
                    deadline_monotonic=deadline_monotonic,
                    raw_case=item.raw_case, admission_mode=cache.admission_mode)
            else:
                if item.candidate is None:
                    raise ModelingError("sweep_finalist_missing_candidate")
                row = full_row_fn(
                    item.parsed, item.candidate, cand_p, common=common,
                    phase=phase, scope=scope, context=context,
                    q_tokens=q_tokens, emit_tokens=emit_tokens, sla_ms=sla_ms,
                    output_budget=output_budget,
                    max_sequences_per_dp=max_sequences_per_dp,
                    b_vram_max=_sweep_integer(screen["b_vram_max"]), static=finalist_capacity(screen),
                    screening=True, admission_mode=cache.admission_mode)
            screen_row_meta(row, cache, sweep_info)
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
            row = timeout_row(
                common, elapsed_s=time.monotonic() - started,
                candidate_timeout_s=candidate_timeout_s)
            screen_row_meta(row, cache, sweep_info)
            write_checkpoint_row(stream, row)
            if progress_callback is not None:
                progress_callback(row)
            yield row
        except UnmodeledCapabilityError:
            raise
        except (ModelingError, ValueError) as exc:
            row = static_row(common, reason=str(exc), kind="topology",
                             elapsed_ms=(time.monotonic() - started) * MS_PER_S)
            row["evaluation_stage"] = FULL_STAGE
            screen_row_meta(row, cache, sweep_info)
            write_checkpoint_row(stream, row)
            if progress_callback is not None:
                progress_callback(row)
            yield row
        finally:
            ACTIVE_DEADLINE_MONO.reset(token)


if __name__ == "__main__":
    main()
