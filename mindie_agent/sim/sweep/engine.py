# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic candidate identity, static screening and cached sweep evaluation.

[Role] Turn one declared case and a candidate parallel spec into a complete
  sweep row, rejecting structurally invalid or capacity-infeasible candidates
  before any graph lowering, and reusing homogeneous replica results.
[Invariants] A candidate id is a pure function of model/runtime, hardware,
  phase boundary and the complete parallel spec. Static rejection happens
  before ``target_graphs``. A replica-equivalent projection scales only DP
  totals; per-replica step latency, capacity and weight bytes stay identical.
  Cache entries carry no mutable Engine or ledger state.
[Timeouts & Locks]
  Cooperative monotonic deadlines only; no signals, threads or subprocesses.
[Side-Effect Policy]
  Pure evaluation; the caller owns JSONL streaming and checkpoint repair.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from contextvars import Token
from dataclasses import replace
from enum import StrEnum
from typing import NotRequired, Protocol, TypeAlias, TypedDict, TypeVar

from mindie_agent.contracts.ir.spine import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.weights import stage_weight_bytes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.accel_bridge import EPOCH_ENABLED
from mindie_agent.sim.prediction.runtime.accel_loader import load_prebuilt_accel
from mindie_agent.sim.prediction.runtime.accel_sync import resolve_mode
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO, check_active_deadline
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
    wire_integer,
    wire_number,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.parallel import (
    ParallelSpec,
    local_kv_heads,
    local_query_heads,
    right_padded_sequence_parallel,
)
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.override_codec import parse_bool_token
from mindie_agent.sim.sweep.resize import (
    _PcpAttention,
    enumerate_parallel_candidates,
    materialize_machine_for_devices,
)
from mindie_agent.sim.sweep.wire import SweepFields

Memory = CanonicalOriginSpine.Memory
DEFAULT_SLA_SCENARIOS = CanonicalOriginSpine.DEFAULT_SLA_SCENARIOS
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
_vram_max_sequences_per_dp = CanonicalOriginSpine.vram_max_sequences_per_dp
capacity_window = CanonicalOriginSpine.capacity_window
solve_sla_sizing = CanonicalOriginSpine.solve_sla_sizing
local_tp_spans_dp = CanonicalOriginSpine.local_tp_spans_dp
validate_local_projection_tp = CanonicalOriginSpine.validate_local_projection_tp
parse_case = CanonicalOriginSpine.parse_case

CANDIDATE_ID_HEX_LEN = 32
CANDIDATE_ID_KEY = "candidate_id"


class EvaluationStage(StrEnum):
    UNSPECIFIED = ""
    STATIC = "static_validation"
    SCREEN = "b1_screen"
    FULL = "full_sla"
    LOCKED = "locked_plan"
    TIMEOUT = "timeout"


class SweepScope(StrEnum):
    MODEL = "model"
    BODY = "body"


class StaticKind(StrEnum):
    CAPACITY = "capacity"
    TOPOLOGY = "topology"
    OK = "ok"


class StaticStatus(StrEnum):
    CAPACITY = "capacity_infeasible"
    BEFORE_EVALUATION = "infeasible_before_evaluation"


class _EngineMode(StrEnum):
    PYTHON = "python"
    C = "c"
    AUTO = "auto"


STATIC_STAGE = EvaluationStage.STATIC
B1_STAGE = EvaluationStage.SCREEN
FULL_STAGE = EvaluationStage.FULL
LOCKED_STAGE = EvaluationStage.LOCKED
TIMEOUT_STAGE = EvaluationStage.TIMEOUT
DEFAULT_MAX_SEQUENCES = 256
LOCKED_PROGRAM_ERROR = "fixed_plan_sweep_not_implemented"
MS_PER_S = 1000.0
NS_PER_MS = 1_000_000.0
PARETO_EPS = 1e-12
SCREEN_BATCH = 1
ScreenStep: TypeAlias = Callable[[CaseSpec, StepRequest], EvaluatedOriginReceipt]
BASELINE_SCENARIO: tuple[dict[str, str | float], ...] = (
    {"id": "baseline", "label": "1x Baseline", "hbm_bw_scale": 1.0,
     "cube_flops_scale": 1.0, "vector_ops_scale": 1.0, "link_bw_scale": 1.0},
)


def _canonical(value: JsonTree) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=repr, ensure_ascii=False)


def _digest(value: JsonTree) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _derivation(parsed: CaseSpec) -> dict[str, str] | None:
    assumptions = dict(parsed.machine.assumptions)
    if "derivation.base" not in assumptions or not assumptions["derivation.base"]:
        return None
    return {"base": assumptions["derivation.base"],
            **{str(key): value for key, value in assumptions.items()
               if str(key).startswith("derivation.")}}


SweepRow: TypeAlias = dict[str, JsonTree]
_ScreenRow = TypeVar("_ScreenRow", bound=Mapping[str, JsonTree])


class LockedPlanIdentity(TypedDict):
    b: int
    plan_identity: str


def _software_json(rt: Software) -> dict[str, PlainJsonValue]:
    return {
        "max_num_batched_tokens": rt.max_num_batched_tokens, "max_num_seqs": rt.max_num_seqs, "max_model_len": rt.max_model_len,
        "max_num_input_tokens": rt.max_num_input_tokens.value if rt.max_num_input_tokens.present else None,
        "enable_chunked_prefill": rt.enable_chunked_prefill, "kv_block_size": rt.kv_block_size,
        "gpu_memory_utilization": rt.gpu_memory_utilization, "parallel": plain_json_object(rt.parallel.to_dict()),
        "pp_layer_partition": list(rt.pp_layer_partition.value) if rt.pp_layer_partition.present else None,
        "pp_microbatches": rt.pp_microbatches, "async_scheduling": rt.async_scheduling, "graph_mode": rt.graph_mode,
        "graph_capture_mode": rt.graph_capture_mode, "enable_torch_compile": rt.enable_torch_compile,
        "enable_npugraph_ex": rt.enable_npugraph_ex, "graph_buckets": list(rt.graph_buckets),
        "graph_capture_keys": list(rt.graph_capture_keys), "piecewise_capture_keys": list(rt.piecewise_capture_keys),
        "decode_cudagraph_capture_request_sizes": list(rt.decode_cudagraph_capture_request_sizes), "mixed_mode": rt.mixed_mode,
        "splitting_ops": list(rt.splitting_ops.value) if rt.splitting_ops.present else None,
        "invalid_full_modes": rt.invalid_full_modes, "ep_alltoall_high_throughput": rt.ep_alltoall_high_throughput,
        "multistream_overlap_shared_expert": rt.multistream_overlap_shared_expert, "moe_recipe": rt.moe_recipe,
        "mc2_chunks": rt.mc2_chunks, "mtp_acceptance_length": rt.mtp_acceptance_length.value if rt.mtp_acceptance_length.present else None,
        "recover_ssm": rt.recover_ssm, "engram_cpu_offload": rt.engram_cpu_offload, "stack_impl": rt.stack_impl,
        "stack_version": rt.stack_version, "kernel_format": rt.kernel_format, "kernels": plain_json_object(rt.kernels),
        "submission": plain_json_object(normalize_json_object(rt.submission)),
        "serving_io": plain_json_object(rt.serving_io), "attention_policy": plain_json_object(rt.attention_policy),
        "routing": plain_json_object(rt.routing), "tensor_layouts": plain_json_object(rt.tensor_layouts),
        "final_norm_scope": rt.final_norm_scope, "lowering_passes": list(rt.lowering_passes),
        "memory": plain_json_object(rt.memory), "collective_startup_mode": rt.collective_startup_mode,
        "matrix_compute_policy": rt.matrix_compute_policy, "prefix_cache_mode": rt.prefix_cache_mode,
        "prefix_read_mode": rt.prefix_read_mode, "homogeneous_graph_reuse": rt.homogeneous_graph_reuse,
        "stack_context": plain_json_value(canonical_json_value(rt.stack_context)),
        "admission": plain_json_value(canonical_json_value(rt.admission)),
        "sharding_overrides": plain_json_value(canonical_json_value(rt.sharding_overrides)),
        "speculative_input": plain_json_value(canonical_json_value(rt.speculative_input)),
        "resolved_moe_comm": (
            {"enable_fused_mc2": rt.resolved_moe_comm.value.enable_fused_mc2, "mega_moe_supported": rt.resolved_moe_comm.value.mega_moe_supported}
            if rt.resolved_moe_comm.present else None
        ),
    }


def compute_sweep_candidate_id(
    parsed: CaseSpec, cand_p: ParallelSpec, *, cand_devices: int,
    ranks_per_node: int, phase: str, scope: str, context: int,
    q_tokens: int, emit_tokens: float, output_budget: int, sla_ms: float,
    max_sequences_per_dp: int, lock_parallel: bool,
    locked_plan: LockedPlanIdentity | None = None,
    two_stage: bool = False,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ledger_sha256: str | None = None,
) -> str:
    """Deterministic 32-hex identity before any static or graph evaluation."""
    model, runtime = parsed.model, parsed.runtime
    model_runtime: SweepRow = {
        "model": plain_json_object(model.to_dict()),
        "runtime": _software_json(runtime),
        "workload": parsed.workload.to_dict(),
        "slo": plain_json_object(parsed.slo.to_dict()),
    }
    derivation = _derivation(parsed)
    base_sku = (str(derivation["base"]) if derivation
                else str(parsed.machine.sku))
    derived_sku = str(parsed.machine.sku)
    die_digest = _digest(plain_json_object(parsed.machine.to_dict()))
    hardware_identity: SweepRow = {
        "base_sku": base_sku, "derived_sku": derived_sku,
        "derivation": derivation, "num_devices": int(cand_devices),
        "ranks_per_node": int(ranks_per_node), "die_digest": die_digest,
    }
    phase_boundary: SweepRow = {
        "phase": phase, "scope": scope, "context": int(context),
        "tokens_per_seq": int(q_tokens),
        "emitted_tokens_per_seq": float(emit_tokens),
        "output_budget": int(output_budget), "sla_ms": float(sla_ms),
        "max_sequences_per_dp": int(max_sequences_per_dp),
        "lock_parallel": bool(lock_parallel),
        "two_stage": two_stage,
    }
    payload: SweepRow = {
        "model_runtime_digest": _digest(model_runtime),
        "admission_mode": admission_mode.value,
        "ledger_sha256": load_five_tuple_ledger().ledger_sha256 if ledger_sha256 is None else ledger_sha256,
        "hardware_identity": hardware_identity,
        "phase_boundary": phase_boundary,
        "parallel_spec": parallel_report(cand_p),
    }
    if locked_plan is not None:
        payload["locked_plan"] = {
            "b": locked_plan["b"],
            "plan_identity": str(locked_plan["plan_identity"]),
        }
    return _digest(payload)[:CANDIDATE_ID_HEX_LEN]


def _numeric_field(value: JsonTree) -> int | float | str:
    if not isinstance(value, (int, float, str)):
        raise ModelingError(f"invalid_sweep_numeric_value:{value!r}")
    return value


def _sweep_number(value: JsonTree) -> float:
    return float(_numeric_field(value))


def _sweep_integer(value: JsonTree) -> int:
    return int(_numeric_field(value))


def parallel_report(spec: ParallelSpec) -> SweepRow:
    return {**plain_json_object(spec.to_dict()), "dcp": spec.dcp}


def _parallel_short(spec: ParallelSpec) -> dict[str, int]:
    result = {"dp": spec.dp, "tp": spec.tp, "ep": spec.ep, "pp": spec.pp, "pcp": spec.pcp}
    if spec.dcp > 1:
        result["dcp"] = int(spec.dcp)
    return result


def c11_backend_active() -> bool:
    """Probe the validated native library under the current Engine policy."""
    accel = os.getenv("MINDIE_SIM_ACCEL")
    backend = os.getenv("MINDIE_SIM_ENGINE_BACKEND")
    return bool(
        EPOCH_ENABLED
        and not parse_bool_token(os.getenv("MINDIE_SIM_DISABLE_ACCEL") or "0", "MINDIE_SIM_DISABLE_ACCEL")
        and _EngineMode(resolve_mode(Slot.of(accel) if accel is not None else EMPTY_SLOT)) is not _EngineMode.PYTHON
        and _EngineMode(resolve_mode(Slot.of(backend) if backend is not None else EMPTY_SLOT)) is not _EngineMode.PYTHON
        and load_prebuilt_accel().present
    )


def kv_replication_fields(model: ModelSpec, cand_p: ParallelSpec) -> SweepRow:
    """Transparent non-blocking KV-cache replication metadata for sweep rows."""
    from mindie_agent.sim.catalog.context_parallel import kv_cache_replication_info
    from mindie_agent.sim.schema.common import UnmodeledCapabilityError

    try:
        info = kv_cache_replication_info(model, cand_p)
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError):
        return {
            "kv_cache_replicated_tp": False,
            "kv_cache_replication_factor": 1,
            "canonical_kv_sharding": "invalid",
        }
    return {
        "kv_cache_replicated_tp": bool(info["kv_cache_replicated_tp"]),
        "kv_cache_replication_factor": wire_integer(info["kv_cache_replication_factor"], "kv_cache_replication_factor_invalid"),
        "canonical_kv_sharding": str(info["canonical_kv_sharding"]),
    }


def compute_pareto_frontier(rows: list[SweepRow]) -> list[SweepRow]:
    """Mark exact multi-objective dominance on (tps_per_die, concurrency, -step)."""
    feasible = []
    for row in rows:
        step = _pareto_step(row)
        row["pareto_optimal"] = False
        if "feasible" in row and row["feasible"] and step is not None:
            feasible.append((row, _sweep_number(row["tps_per_die"]),
                             _sweep_integer(row["total_feasible_concurrency"]), step))
    for row, tps, concurrent, step in feasible:
        row["pareto_optimal"] = not any(
            other is not row
            and other_tps >= tps - PARETO_EPS
            and other_concurrent >= concurrent
            and other_step <= step + PARETO_EPS
            and (other_tps > tps + PARETO_EPS or other_concurrent > concurrent
                 or other_step < step - PARETO_EPS)
            for other, other_tps, other_concurrent, other_step in feasible
        )
    return [row for row in rows if row["pareto_optimal"]]


def _pareto_step(row: Mapping[str, JsonTree]) -> float | None:
    for key in ("step_ms_at_b1", "step_ms_at_retained_b"):
        if key in row and row[key] is not None:
            return _sweep_number(row[key])
    return None


class SweepEvaluationCache:
    """Zero-mutation cross-candidate reuse accounting."""

    def __init__(
        self, *, screen_step: ScreenStep = CanonicalOriginSpine._evaluate_sla_step,
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> None:
        if not isinstance(admission_mode, SimulationAdmissionMode):
            raise ModelingError(f"five_tuple_invalid_admission_mode:{admission_mode!r}")
        self.screen_step = screen_step
        self.admission_mode = admission_mode
        self.ledger_sha256 = load_five_tuple_ledger().ledger_sha256
        self.model_spec_reuses = 0
        self.machine_materialization_hits = 0
        self.machine_materialization_misses = 0
        self.static_topology_rejections = 0
        self.static_capacity_rejections = 0
        self.evaluation_context_hits = 0
        self.evaluation_context_misses = 0
        self.replica_equivalence_hits = 0
        self.replica_equivalence_misses = 0
        self.prepared_program_hits = 0
        self.prepared_program_misses = 0
        self._machines: dict[tuple[str, int], Hardware] = {}
        self._replica: dict[tuple[Hashable, ...], SweepRow] = {}

    def machine(self, derivation_key: str, devices: int, factory: Callable[[], Hardware]) -> Hardware:
        key = (derivation_key, int(devices))
        if key in self._machines:
            self.machine_materialization_hits += 1
            return self._machines[key]
        self.machine_materialization_misses += 1
        value = factory()
        self._machines[key] = value
        return value

    def replica_result(self, key: tuple[Hashable, ...]) -> SweepRow | None:
        value = self._replica.get(key)
        if value is None:
            self.replica_equivalence_misses += 1
        else:
            self.replica_equivalence_hits += 1
        return value

    def store_replica_result(self, key: tuple[Hashable, ...], row: SweepRow) -> None:
        self._replica[key] = dict(row)

    def record_static_rejection(self, row: SweepRow) -> bool:
        if row["evaluation_stage"] != EvaluationStage.STATIC:
            return False
        if StaticStatus(str(row["feasibility_status"])) is StaticStatus.CAPACITY:
            self.static_capacity_rejections += 1
        else:
            self.static_topology_rejections += 1
        return True

    def stats(self) -> dict[str, int]:
        return {
            "model_spec_reuses": int(self.model_spec_reuses), "machine_materialization_hits": int(self.machine_materialization_hits),
            "machine_materialization_misses": int(self.machine_materialization_misses), "static_topology_rejections": int(self.static_topology_rejections),
            "static_capacity_rejections": int(self.static_capacity_rejections), "evaluation_context_hits": int(self.evaluation_context_hits),
            "evaluation_context_misses": int(self.evaluation_context_misses), "replica_equivalence_hits": int(self.replica_equivalence_hits),
            "replica_equivalence_misses": int(self.replica_equivalence_misses), "prepared_program_hits": int(self.prepared_program_hits),
            "prepared_program_misses": int(self.prepared_program_misses),
        }


def _local_head_validation(model: ModelSpec, cand_p: ParallelSpec,
                           mla_replicate: bool) -> None:
    if mla_replicate:
        return
    local_query_heads(model.num_heads, cand_p.tp)
    for plan in model.layer_plans:
        if int(plan.num_heads) > 0:
            local_query_heads(plan.num_heads, cand_p.tp)
        if plan.attention == _PcpAttention.GQA and int(plan.num_kv_heads) > 0:
            local_kv_heads(plan.num_kv_heads, cand_p.tp)
        if plan.attention in {_PcpAttention.GDN, _PcpAttention.KDA}:
            linear_heads = plan.linear_value_heads or plan.linear_heads or 1
            if linear_heads % cand_p.tp != 0:
                raise ModelingError(
                    f"linear_state_heads_not_divisible_by_tp:"
                    f"{linear_heads}%{cand_p.tp}")


class CandidateCapacity(TypedDict):
    weight_bytes: float | None
    kv_bytes_per_token: float | None


class _StaticMemory(Protocol):
    @property
    def capacity(self) -> Sequence[Sequence[float]]: ...

    @property
    def weights(self) -> Sequence[float]: ...


class StaticCandidate(CandidateCapacity):
    ok: bool
    kind: str
    reason: str | None
    memory: _StaticMemory | None
    b_vram_max_joint: int
    case: NotRequired[CaseSpec]
    b_vram_max_sync: NotRequired[int]
    b_vram_max_async: NotRequired[int]


def validate_candidate_statically(
    parsed: CaseSpec, cand_p: ParallelSpec, *,
    cand_devices: int, cand_machine: Hardware, part: Sequence[int] | None,
    phase: str, context: int, q_tokens: int, emit_tokens: float,
    output_budget: int, max_sequences_per_dp: int,
) -> StaticCandidate:
    """Cheap topology/capacity rejection before any graph lowering."""
    if cand_p.world_size != cand_devices:
        raise ModelingError(
            f"parallel_world_size_mismatch:{cand_p.world_size}!={cand_devices}")
    model = parsed.model
    mla_replicate = bool(model.cache_policy.mla_replicate)
    _local_head_validation(model, cand_p, mla_replicate)
    validate_parallel(cand_p, model, layer_partition=Slot.of(part) if part else EMPTY_SLOT)
    cand_machine.validate_placement(cand_p)
    cand_case = build_candidate_case(parsed, cand_machine, cand_p, tuple(part or ()))
    if cand_p.linear_sharding.placements:
        validate_local_projection_tp(cand_case)
    runtime = cand_case.runtime
    exec_ov = runtime.execution_overrides
    offload_spec = exec_ov.offload.value if exec_ov.offload.present else None
    has_weight_offload = (
        offload_spec is not None
        and (offload_spec.expert_ddr_ratio > 0.0 or offload_spec.weight_ddr_ratio > 0.0)
    ) or exec_ov.offload_policy.present
    include_draft = model.auxiliary.present
    if not has_weight_offload:
        weights = stage_weight_bytes(
            model, cand_p, cand_machine.ranks_per_node,
            include_draft=include_draft,
            include_engram_tables=Slot.of(not runtime.engram_cpu_offload),
            layer_partition=Slot.of(part) if part else EMPTY_SLOT,
            enable_shared_expert_dp=runtime.sharding_overrides.enable_shared_expert_dp,
        )
        if weights:
            util = float(runtime.gpu_memory_utilization)
            width = max(1, int(cand_p.tp) * int(cand_p.pcp))
            total_replicas = max(1, int(cand_p.dp) * int(cand_p.external_dp))
            for replica in range(total_replicas):
                for stage in range(min(int(cand_p.pp), len(weights))):
                    first = (replica * int(cand_p.pp) + stage) * width
                    stage_dies = cand_machine.dies[first:first + width]
                    if not stage_dies:
                        continue
                    stage_usable = min(float(die.memory_bytes) for die in stage_dies) * util
                    if float(weights[stage]) > stage_usable:
                        return {
                            "ok": False, "kind": StaticKind.CAPACITY,
                            "reason": "capacity_exceeded:weights_exceed_usable_hbm",
                            "weight_bytes": float(weights[stage]), "kv_bytes_per_token": None,
                            "memory": None, "b_vram_max_joint": 0,
                        }
    memory = Memory(cand_case, workspace_tokens=max(1, int(q_tokens)))
    capacities: Sequence[Sequence[float]] = memory.capacity
    if min(capacity for row in capacities for capacity in row) < 0.0:
        return {
            "ok": False, "kind": StaticKind.CAPACITY,
            "reason": "capacity_exceeded:weights_and_workspace_exceed_usable_hbm",
            "weight_bytes": float(max(memory.weights)), "kv_bytes_per_token": None,
            "memory": memory, "b_vram_max_joint": 0,
        }
    b1 = capacity_window(
        cand_case, phase=phase, context=context, tokens_per_seq=q_tokens,
        sequences=1, output_budget=output_budget,
        emitted_tokens_per_seq=emit_tokens, memory=memory)
    decode_q, decode_emit = _resolve_speculative_tokens(
        cand_case, output_budget=output_budget, tokens_per_seq=None,
        emitted_tokens_per_seq=None, phase="decode")
    if phase == Phase.PREFILL:
        lifecycle = capacity_window(
            cand_case, phase="decode", context=context + int(q_tokens),
            tokens_per_seq=decode_q, sequences=1, output_budget=output_budget,
            emitted_tokens_per_seq=decode_emit, memory=None)
        fits = bool(b1["fits"] and lifecycle["fits"])
    else:
        fits = bool(b1["fits"])
    if not fits:
        return {
            "ok": False, "kind": StaticKind.CAPACITY,
            "reason": "capacity_exceeded:b1_kv_or_lifecycle_state_exceeds_hbm",
            "weight_bytes": float(max(memory.weights)), "kv_bytes_per_token": None,
            "memory": memory, "b_vram_max_joint": 0,
        }
    b_sync = _vram_max_sequences_per_dp(
        cand_case, context=context, tokens_per_seq=q_tokens,
        output_budget=output_budget, emitted_tokens_per_seq=emit_tokens,
        async_scheduling=False, phase=phase, memory=memory)
    b_async = _vram_max_sequences_per_dp(
        cand_case, context=context, tokens_per_seq=q_tokens,
        output_budget=output_budget, emitted_tokens_per_seq=emit_tokens,
        async_scheduling=True, phase=phase, memory=memory)
    if cand_case.runtime.memory:
        b_active = _vram_max_sequences_per_dp(
            cand_case, context=context, tokens_per_seq=q_tokens,
            output_budget=output_budget, emitted_tokens_per_seq=emit_tokens,
            async_scheduling=None, phase=phase, memory=memory)
    else:
        b_active = b_async if cand_case.runtime.async_scheduling else b_sync
    b_joint = b_active
    if phase == Phase.PREFILL:
        life_active = _vram_max_sequences_per_dp(
            cand_case, context=context + int(q_tokens),
            tokens_per_seq=decode_q, output_budget=output_budget,
            emitted_tokens_per_seq=decode_emit,
            async_scheduling=(None if cand_case.runtime.memory
                              else bool(cand_case.runtime.async_scheduling)),
            phase="decode")
        b_joint = min(b_joint, life_active)
    return {
        "ok": b_joint > 0, "kind": StaticKind.OK if b_joint > 0 else StaticKind.CAPACITY,
        "case": cand_case,
        "reason": None if b_joint > 0 else
        "capacity_exceeded:b1_kv_or_lifecycle_state_exceeds_hbm",
        "weight_bytes": float(max(memory.weights)),
        "memory": memory,
        "kv_bytes_per_token": float(max(memory.cache_bytes(
            max(1, int(context)), padded=False))) / max(1, int(context)),
        "b_vram_max_sync": max(0, int(min(b_sync, max_sequences_per_dp))),
        "b_vram_max_async": max(0, int(min(b_async, max_sequences_per_dp))),
        "b_vram_max_joint": max(0, int(min(b_joint, max_sequences_per_dp))),
    }


def static_row(common: Mapping[str, JsonTree], *, reason: str, kind: str,
               elapsed_ms: float) -> SweepRow:
    capacity = kind == StaticKind.CAPACITY
    return {
        **dict(common), "status": "infeasible", "feasible": False, "reason": reason, "rejection_reason": reason,
        "evaluation_stage": STATIC_STAGE, "is_screening_estimate": False, "plan_mode": "reselected_parallel",
        "evaluation_boundary": "candidate_rejected_before_graph_evaluation",
        "feasibility_status": (StaticStatus.CAPACITY if capacity else StaticStatus.BEFORE_EVALUATION),
        "weight_bytes_per_die": None, "kv_bytes_per_token_per_die": None, "b_sla": 0, "b_vram_max": 0, "b_feasible": 0,
        "b_sla_is_proven_max": False, "total_feasible_concurrency": 0, "latency_candidate": None, "feasible_candidate": None,
        "step_ms_at_b1": None, "step_ms_feasible": None, "tps_at_b1": 0.0, "tps_feasible": 0.0, "tps_per_die": 0.0,
        "network_mbu": None, "network_cube_mfu": None, "network_vec_mfu": None, "network_link_util": None,
        "search": {"method": ("static_capacity_precheck" if capacity else "static_topology_precheck"), "evaluated_candidates": [], "b_sla_is_proven_max": False},
        "elapsed_ms": float(elapsed_ms),
    }


def b1_screen(parsed: CaseSpec, cand_case: CaseSpec, cand_p: ParallelSpec,
              *, common: Mapping[str, JsonTree],
              phase: str, scope: str, context: int, q_tokens: int,
              emit_tokens: float, sla_ms: float, b_vram_max: int,
              max_sequences_per_dp: int, output_budget: int = 0,
              static: CandidateCapacity | None = None,
              screen_step: ScreenStep = CanonicalOriginSpine._evaluate_sla_step,
              admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING) -> SweepRow:
    """Measure a canonical one-sequence step for screening only."""
    start = time.monotonic()
    check_active_deadline()
    request = StepRequest(
        operator_choice(phase, ("decode", "prefill", "denoise_step", "text_encode", "vae_decode", "vision_encode")),
        tokens=q_tokens, context=context, sequences=SCREEN_BATCH, scope=operator_choice(scope, ("model", "body")),
        admission_mode=admission_mode,
    )
    receipt = screen_step(cand_case, request)
    step = receipt.summary.step_span_ns / NS_PER_MS
    screen_lb_ms = receipt.summary.l_star_step_us / MS_PER_S
    fleet_dp = int(cand_p.dp) * max(1, cand_p.external_dp)
    tps = (fleet_dp * float(emit_tokens) * MS_PER_S / step
           if step > 0.0 else 0.0)
    eff_max = max(0, min(int(max_sequences_per_dp), int(b_vram_max)))
    passes_b1 = step <= sla_ms
    eligible = screen_lb_ms <= sla_ms
    return {
        **dict(common), "status": "screened", "feasible": False, "reason": None, "rejection_reason": None,
        "evaluation_stage": B1_STAGE, "is_screening_estimate": True, "evaluation_boundary": "b1_canonical_step",
        "b1_feasible": True, "b1_sla_pass": passes_b1, "b1_screen_eligible": eligible, "b1_pareto_optimal": False,
        "feasibility_status": ("b1_screen_pass_pending_full_sla" if passes_b1 else "b1_screen_sla_exceeded"),
        "plan_mode": "reselected_parallel",
        "weight_bytes_per_die": static["weight_bytes"] if static is not None else None,
        "kv_bytes_per_token_per_die": static["kv_bytes_per_token"] if static is not None else None,
        "b_sla": 0, "b_vram_max": int(b_vram_max), "b_feasible": 0, "b_sla_is_proven_max": False,
        "total_feasible_concurrency": 0, "latency_candidate": None, "feasible_candidate": None,
        "step_ms_at_b1": step, "step_ms_feasible": None, "tps_at_b1": tps, "tps_screen_b1": tps,
        "tps_feasible": 0.0, "tps_per_die": 0.0, "max_concurrency_bound": eff_max * fleet_dp,
        "upper_tps_per_die": (eff_max * tps / _sweep_number(common["num_devices"]) if common["num_devices"] else 0.0),
        "screen_sla_ms": float(sla_ms), "screen_lower_bound_ms": screen_lb_ms, "operator_sum_screen_ms": None,
        "graph_step_ms": step, "graph_ttft_ms": (step if (phase, scope) == (Phase.PREFILL, SweepScope.MODEL) else None),
        "network_mbu": None, "network_cube_mfu": None, "network_vec_mfu": None, "network_link_util": None,
        "search": {"method": "b1_canonical_step", "evaluated_candidates": [SCREEN_BATCH], "b_sla_is_proven_max": False},
        "elapsed_ms": (time.monotonic() - start) * MS_PER_S,
    }


def full_row(parsed: CaseSpec, cand_case: CaseSpec, cand_p: ParallelSpec,
             *, common: Mapping[str, JsonTree],
             phase: str, scope: str, context: int, q_tokens: int,
             emit_tokens: float, sla_ms: float, output_budget: int,
             max_sequences_per_dp: int, b_vram_max: int,
             static: CandidateCapacity, screening: bool = False,
             evaluate_step: ScreenStep = CanonicalOriginSpine._evaluate_sla_step,
             admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING) -> SweepRow:
    start = time.monotonic()
    check_active_deadline()
    result = solve_sla_sizing(
        cand_case, sla_ms=sla_ms, context=context, phase=phase, scope=scope,
        tokens_per_seq=q_tokens, output_budget=output_budget,
        emitted_tokens_per_seq=emit_tokens,
        max_sequences_per_dp=max_sequences_per_dp,
        scenarios=BASELINE_SCENARIO, evaluate_step=evaluate_step, admission_mode=admission_mode)
    scen = result["scenarios"][0]
    payload = scen["feasible_candidate"]
    candidate = None if payload is None else plain_json_object(normalize_json_object(payload, path="feasible_candidate"))
    feasible = candidate is not None
    b_sla = _sweep_integer(scen["b_sla"])
    b_vram = _sweep_integer(scen["b_vram_max"])
    b_feasible = _sweep_integer(candidate["b"]) if candidate is not None else 0
    tps_feasible = (_sweep_number(candidate["tps_feasible"])
                    if candidate is not None and "tps_feasible" in candidate
                    else _sweep_number(scen["tps_feasible"]))
    fleet_dp = int(cand_p.dp) * max(1, cand_p.external_dp)
    search = SweepFields(normalize_json_object(scen["search"]), "sla.search")
    row: SweepRow = {
        **dict(common),
        "status": "feasible" if feasible else "sla_or_vram_exceeded",
        "feasible": feasible,
        "reason": None if feasible else scen["feasibility_status"],
        "rejection_reason": None if feasible else scen["feasibility_status"],
        "evaluation_stage": FULL_STAGE, "is_screening_estimate": False,
        "plan_mode": "reselected_parallel",
        "evaluation_boundary": "complete_candidate_graph_and_capacity",
        "feasibility_status": scen["feasibility_status"],
        "weight_bytes_per_die": static["weight_bytes"],
        "kv_bytes_per_token_per_die": static["kv_bytes_per_token"],
        "b_sla": b_sla, "b_vram_max": b_vram, "b_feasible": b_feasible,
        "b_sla_is_proven_max": search.flag("b_sla_is_proven_max"),
        "total_feasible_concurrency": b_feasible * fleet_dp,
        "latency_candidate": scen["latency_candidate"],
        "feasible_candidate": candidate,
        "step_ms_at_b1": _sweep_number(scen["step_ms_at_b1"]),
        "step_ms_feasible": (_sweep_number(candidate["step_ms"])
                             if candidate is not None else None),
        "tps_at_b1": _sweep_number(scen["tps_at_b1"]),
        "tps_feasible": tps_feasible,
        "tps_per_die": tps_feasible / _sweep_number(common["num_devices"]),
        "network_mbu": (_sweep_number(candidate["network_mbu"])
                        if candidate is not None else None),
        "network_cube_mfu": (_sweep_number(candidate["network_cube_mfu"])
                             if candidate is not None else None),
        "network_vec_mfu": (_sweep_number(candidate["network_vec_mfu"])
                            if candidate is not None else None),
        "network_link_util": (_sweep_number(candidate["network_link_util"])
                              if candidate is not None else None),
        "search": scen["search"],
        "elapsed_ms": (time.monotonic() - start) * MS_PER_S,
    }
    # ``graph_step_ms`` is the B1 model-graph span for this candidate; neither
    # field claims a serving latency.  ``graph_ttft_ms`` is only the B1
    # model-prefill span.
    row["graph_step_ms"] = row["step_ms_at_b1"]
    row["graph_ttft_ms"] = (row["step_ms_at_b1"]
                            if (phase, scope) == (Phase.PREFILL, SweepScope.MODEL) else None)
    if screening:
        row["b1_pareto_optimal"] = True
    return row


def finalist_rank_key(row: Mapping[str, JsonTree]) -> tuple[int, float, float, str]:
    """Rank screened finalists by throughput upper bound, excluding only on proven lower bounds."""
    step = _sweep_number(row["step_ms_at_b1"])
    fields = SweepFields(normalize_json_object(row), "screen")
    sla_limit = fields.optional("screen_sla_ms", wire_number)
    if not sla_limit.present:
        sla_limit = SweepFields(fields.section("sweep_meta"), "sweep_meta").optional("sla_ms", wire_number)
    lower_bound = fields.optional("screen_lower_bound_ms", wire_number)
    proven_over_sla = sla_limit.present and lower_bound.present and lower_bound.value > sla_limit.value
    upper_tps = fields.optional("upper_tps_per_die", wire_number).value_or(0.0)
    return (
        1 if proven_over_sla else 0,
        0.0 if proven_over_sla else -upper_tps,
        step,
        resume_key(row),
    )


def select_finalists(
    promoted: Sequence[_ScreenRow], finalist_top_k: int,
) -> list[_ScreenRow]:
    """Global top-K screen ranking across device grids and derivations."""
    ranked = [
        row for row in promoted
        if "step_ms_at_b1" in row and row["step_ms_at_b1"] is not None
    ]
    ranked.sort(key=finalist_rank_key)
    return ranked[:int(finalist_top_k)]


def project_replica_row(base: Mapping[str, JsonTree], *,
                        cand_p: ParallelSpec, devices: int,
                        ranks_per_node: int, candidate_id: str) -> SweepRow:
    """Project a per-replica result to one homogeneous DP cohort."""
    fields = SweepFields(normalize_json_object(base), "base")
    spec = SweepFields(fields.section("parallel_spec") or fields.section("parallel"), "base.parallel")
    base_dp = max(1, spec.integer("dp", 1) * max(1, spec.integer("external_dp", 1)))
    fleet_dp = int(cand_p.dp) * max(1, cand_p.external_dp)
    row = dict(base)
    row.update({
        CANDIDATE_ID_KEY: candidate_id,
        "parallel": _parallel_short(cand_p),
        "parallel_spec": parallel_report(cand_p),
        "num_devices": int(devices), "ranks_per_node": int(ranks_per_node),
        "evaluation_stage": FULL_STAGE,
        "is_screening_estimate": False,
        "reused_candidate_id": base[CANDIDATE_ID_KEY],
    })
    base_b = fields.integer("b_feasible")
    base_tps = fields.number("tps_feasible")
    base_tps_b1 = fields.number("tps_at_b1")
    row["total_feasible_concurrency"] = base_b * fleet_dp
    projected_tps = base_tps / base_dp * fleet_dp
    row["tps_feasible"] = projected_tps
    row["tps_at_b1"] = base_tps_b1 / base_dp * fleet_dp
    row["tps_per_die"] = projected_tps / devices
    return row


def resume_key(row: Mapping[str, JsonTree]) -> str:
    if CANDIDATE_ID_KEY not in row:
        return ""
    identity = row[CANDIDATE_ID_KEY]
    return "" if identity is None else str(identity)


def set_deadline(candidate_timeout_s: float | None,
                 outer_deadline: float | None) -> Token[Slot[float]]:
    now = time.monotonic()
    limits = []
    if candidate_timeout_s is not None:
        limits.append(now + float(candidate_timeout_s))
    if outer_deadline is not None:
        limits.append(float(outer_deadline))
    return ACTIVE_DEADLINE_MONO.set(Slot.of(min(limits)) if limits else EMPTY_SLOT)


def timeout_row(common: Mapping[str, JsonTree], *, elapsed_s: float,
                candidate_timeout_s: float) -> SweepRow:
    reason = (f"candidate_timeout_exceeded:{elapsed_s:.3f}s"
              f">{float(candidate_timeout_s):.3f}s")
    return {
        **dict(common), "status": "timeout", "feasible": False,
        "evaluation_stage": TIMEOUT_STAGE, "is_screening_estimate": False,
        "feasibility_status": "candidate_timeout",
        "reason": reason, "rejection_reason": reason,
        "b_sla": 0, "b_vram_max": 0, "b_feasible": 0,
        "b_sla_is_proven_max": False, "total_feasible_concurrency": 0,
        "step_ms_at_b1": None, "step_ms_feasible": None,
        "tps_at_b1": 0.0, "tps_feasible": 0.0, "tps_per_die": 0.0,
        "search": {"method": "bounded_candidate_timeout",
                   "evaluated_candidates": [],
                   "b_sla_is_proven_max": False},
        "elapsed_ms": float(elapsed_s) * MS_PER_S,
    }


def _rebind_sequence_parallel(case: CaseSpec, parallel: ParallelSpec) -> CaseSpec:
    """Bind sequence parallelism to a candidate topology while keeping caller intent."""
    runtime = case.runtime
    kernels = dict(runtime.kernels)
    was_enabled = "sequence_parallel" in kernels and bool(kernels["sequence_parallel"])
    enabled = was_enabled and parallel.tp > 1
    if enabled == was_enabled:
        return case
    if enabled:
        kernels["sequence_parallel"] = dict(right_padded_sequence_parallel())
    else:
        kernels.pop("sequence_parallel", None)
    return replace(case, runtime=replace(runtime, kernels=kernels))


def build_candidate_case(parsed: CaseSpec, machine: Hardware,
                         cand_p: ParallelSpec, part: Sequence[int]) -> CaseSpec:
    rebound = _rebind_sequence_parallel(parsed, cand_p)
    return replace(
        rebound, machine=machine,
        runtime=replace(rebound.runtime, parallel=cand_p,
                        pp_layer_partition=Slot.of(tuple(part)) if part else EMPTY_SLOT))


def candidate_devices(raw: Mapping[str, JsonTree], num_devices: int | None) -> int:
    if num_devices is not None:
        return int(num_devices)
    axes = SweepFields(normalize_json_object(raw), "candidate")
    ext_dp = axes.integer("external_dp" if "external_dp" in raw else "external_data_parallel_size", 1)
    return max(1, axes.integer("dp", 1) * axes.integer("tp", 1)
               * axes.integer("pp", 1) * axes.integer("pcp", 1) * ext_dp)


def enumerate_case_candidates(
    parsed: CaseSpec, *, num_devices: int | None, allow_dp: bool,
    allow_ep: bool, allow_pp: bool, allow_pcp: bool,
    allow_dcp: bool = False,
    candidate_tps: Sequence[int] | None, ep_candidates: Sequence[int] | None,
    pp_candidates: Sequence[int] | None, pcp_candidates: Sequence[int] | None,
    dcp_candidates: Sequence[int] | None = None,
    explicit: Sequence[Mapping[str, JsonTree]] | None,
) -> list[dict[str, PlainJsonValue]]:
    if explicit is not None:
        return [plain_json_object(normalize_json_object(item)) for item in explicit]
    devices = (int(num_devices) if num_devices is not None
               else len(parsed.machine.dies))
    return [dict(candidate) for candidate in enumerate_parallel_candidates(
        parsed, num_devices=devices, allow_dp=allow_dp, allow_ep=allow_ep,
        allow_pp=allow_pp, allow_pcp=allow_pcp, allow_dcp=allow_dcp,
        candidate_tps=candidate_tps, ep_candidates=ep_candidates,
        pp_candidates=pp_candidates, pcp_candidates=pcp_candidates,
        dcp_candidates=dcp_candidates)]


class SweepProbe(TypedDict):
    phase: str
    scope: str
    context: int
    q_tokens: int
    emit_tokens: float
    sla_ms: float
    output_budget: int
    max_sequences_per_dp: int


class CandidateTask(TypedDict):
    case_dict: JsonObject
    raw_case: Mapping[str, JsonTree] | None
    parallel_spec: JsonObject
    num_devices: int
    part: tuple[int, ...]
    common: SweepRow
    probe: SweepProbe
    admission_mode: SimulationAdmissionMode


def evaluate_candidate_worker(task: CandidateTask) -> SweepRow:
    """Pickle-safe worker evaluating one candidate from plain dict payloads."""
    started = time.monotonic()
    parsed = parse_case(task["case_dict"])
    cand_p = ParallelSpec.from_mapping(task["parallel_spec"])
    cand_devices = int(task["num_devices"])
    part = tuple(task["part"] or ())
    common = dict(task["common"])
    probe = task["probe"]
    source = task["raw_case"]
    raw_case = parsed if source is None else source
    machine = materialize_machine_for_devices(parsed, raw_case, cand_devices)
    from mindie_agent.sim.schema.common import UnmodeledCapabilityError

    try:
        static = validate_candidate_statically(
            parsed, cand_p, cand_devices=cand_devices, cand_machine=machine,
            part=part, phase=probe["phase"], context=probe["context"],
            q_tokens=probe["q_tokens"], emit_tokens=probe["emit_tokens"],
            output_budget=probe["output_budget"],
            max_sequences_per_dp=probe["max_sequences_per_dp"])
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        return static_row(
            common, reason=str(exc), kind="topology",
            elapsed_ms=(time.monotonic() - started) * MS_PER_S)
    if not static["ok"]:
        return static_row(
            common, reason=str(static["reason"]), kind=str(static["kind"]),
            elapsed_ms=(time.monotonic() - started) * MS_PER_S)
    row = full_row(
        parsed, static["case"], cand_p, common=common,
        phase=probe["phase"], scope=probe["scope"], context=probe["context"],
        q_tokens=probe["q_tokens"], emit_tokens=probe["emit_tokens"],
        sla_ms=probe["sla_ms"], output_budget=probe["output_budget"],
        max_sequences_per_dp=probe["max_sequences_per_dp"],
        b_vram_max=int(static["b_vram_max_joint"]), static=static, admission_mode=task["admission_mode"])
    return row


__all__ = [
    "BASELINE_SCENARIO", "B1_STAGE", "CANDIDATE_ID_HEX_LEN",
    "DEFAULT_MAX_SEQUENCES", "FULL_STAGE", "LOCKED_PROGRAM_ERROR",
    "SCREEN_BATCH",
    "SweepEvaluationCache", "b1_screen", "build_candidate_case",
    "candidate_devices", "compute_pareto_frontier",
    "compute_sweep_candidate_id", "enumerate_case_candidates",
    "evaluate_candidate_worker", "finalist_rank_key", "full_row", "kv_replication_fields",
    "parallel_report", "project_replica_row", "select_finalists",
    "set_deadline", "static_row", "timeout_row",
    "validate_candidate_statically",
]
