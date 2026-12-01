# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay a compiled hub step and freeze its resource and feature ledgers."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from typing import Protocol

from mindie_agent.sim.hub.roofline import (
    US_PER_MS,
    _union,
    die_coupled_hbm_us,
    kernel_receipt,
    link_peak_gbps,
    ratio,
    step_roofline,
)
from mindie_agent.sim.ir.feature_plan import FeatureExecutionEntry, FeatureExecutionReceipt
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedOriginReceipt,
    StepCaptureSummary,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.ledger import project_memory_capacity
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.execution.cohort_launch import launch_native_cohort
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.graph_analysis import graph_costs
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.operators.moe_transport import (
    bind_native_peer as bind_moe_native_peer,
)
from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping
from mindie_agent.sim.prediction.program.binding import Recipe, RecipeContext
from mindie_agent.sim.prediction.program.stages import KernelProgram, ParallelProgram
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LoweredLeafProgram,
    _SerialProgram,
    _WaveProgram,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec


@dataclass(frozen=True, slots=True)
class _Replay:
    kernels: tuple
    duration_us: float
    resource_cut_us: float
    critical_path_us: float
    scalar_ranks: frozenset[int]
    host_dispatch_work_us: float = 0.0
    exposed_host_bubble_us: float = 0.0
    capture: StepCaptureSummary = StepCaptureSummary()


def leaf_occurrence(op: PhysicalKernelOp, registry) -> PhysicalKernelOp:
    """Bind concrete graph operator names to the registered implementation owner."""
    implementation = op.abi_binding.implementation_id
    owner = next((descriptor.family_name for descriptor in registry.descriptors()
                  if implementation in descriptor.owned_implementation_ids), op.family)
    return replace(op, family=owner) if owner != op.family else op


def leaf_native_binder(program):
    if program.family != "moe_transport":
        raise ModelingError(f"leaf_native_peer_requires_protocol_binder:{program.family}")
    return bind_moe_native_peer


def _op_metadata(rewritten):
    if rewritten is None:
        return {}
    return {(entry.replica, op.op_id): {**dict(op.metadata), "layer": op.layer}
            for entry in rewritten.executable for op in entry.ops}


def _capture_group(kernel, metadata):
    replica, stage, rank, _ = kernel.occurrence_key
    return replica, stage, rank, metadata.get("graph_segment", 0)


def _mutable_graph_task(kernel, metadata, leaf):
    eligibility = kernel.capture_eligibility or (leaf.source.lineage.capture if leaf is not None else None)
    return bool((eligibility and eligibility.requires_mutable_task_update)
                or metadata.get("requires_mutable_task_update"))


def _graph_task_updates(kernels, metadata, lowered):
    layers = defaultdict(set)
    for kernel in kernels:
        replica, _, _, op_id = kernel.occurrence_key
        key = replica, op_id
        raw = metadata.get(key, {})
        if kernel.capture_mode != "eager" and _mutable_graph_task(kernel, raw, lowered.get(key)):
            layers[_capture_group(kernel, raw)].add(raw.get("layer", op_id))
    return {group: len(updated) for group, updated in layers.items()}


def _capture_summary(kernels, metadata, lowered, envelope, *, graph_replays):
    modes, buckets, reasons = set(), set(), set()
    for kernel in kernels:
        replica, _, _, op_id = kernel.occurrence_key
        key = replica, op_id
        raw = metadata.get(key, {})
        leaf = lowered.get(key)
        eligibility = kernel.capture_eligibility or (leaf.source.lineage.capture if leaf is not None else None)
        if kernel.capture_mode == "eager":
            if eligibility and (reason := eligibility.blocker_reason or eligibility.aicpu_fallback_reason):
                reasons.add(reason)
            continue
        modes.add(kernel.capture_mode)
        if bucket := raw.get("graph_bucket") or raw.get("graph_physical_query_rows"):
            buckets.add(bucket)
    updates = sum(_graph_task_updates(kernels, metadata, lowered).values()) if graph_replays else 0
    mode = "aclgraph_piecewise" if "aclgraph_piecewise" in modes else "aclgraph_full"
    return StepCaptureSummary(
        mode if graph_replays else "eager", max(buckets, default=None) if graph_replays else None,
        updates,
        updates * envelope.mutable_task_update_ms * US_PER_MS if envelope else 0.0,
        graph_replays, ",".join(sorted(reasons)) or None,
    )


def _memory(case, graph, plan, requests_by_replica):
    query = max((sum(view.logical_q_len + view.draft_proposal_tokens for view in requests)
                 for requests in requests_by_replica.values()), default=0)
    memory = Memory(case, workspace_tokens=max(1, query))
    return project_memory_capacity(memory.resident_memory_ledger(graph, plan, requests_by_replica))


def _path_floor(dependencies, floors):
    finish = {}
    for op_id in TopologicalSorter(dependencies).static_order():
        finish[op_id] = floors.get(op_id, 0.0) + max((finish[dep] for dep in dependencies.get(op_id, ())), default=0.0)
    return max(finish.values(), default=0.0)


_REPLAY_REPLICA = "hub_typed_replay_replica"


@dataclass(frozen=True, slots=True)
class _StageBindings:
    context: RecipeContext
    link_bytes: float

    def names(self, values):
        return {self.context.resource_names.get(role, role): value for role, value in values.items()}

    def allocations(self, values):
        return tuple(replace(value, pool=self.context.pool_names.get(value.pool, value.pool)) for value in values)

    def stage(self, stage):
        work = self.names(stage.work)
        if self.link_bytes and (amount := stage.work.get("link")):
            del work[self.context.resource_names.get("link", "link")]
            local = set(self.context.resource_names.values())
            work.update((name, demand * amount / self.link_bytes)
                        for name, demand in self.context.work.items() if name not in local)
        return replace(
            stage, work=work, caps=self.names(stage.caps), placement=self.names(stage.placement),
            acquire=self.allocations(stage.acquire), free=self.allocations(stage.free),
            work_units=self.names(stage.work_units), cohort_members=self.names(stage.cohort_members),
            cohort_widened=tuple(self.context.resource_names.get(role, role) for role in stage.cohort_widened),
        )

    def program(self, program):
        match program:
            case KernelProgram():
                return replace(program, stages=tuple(map(self.stage, program.stages)))
            case ParallelProgram() | _SerialProgram():
                return replace(program, programs=tuple(map(self.program, program.programs)))
            case _WaveProgram():
                templates = tuple(replace(
                    template, phases=tuple(replace(phase, stages=tuple(map(self.stage, phase.stages)))
                                           for phase in template.phases),
                    drain=tuple(map(self.stage, template.drain)),
                ) for template in program.templates)
                return replace(program, templates=templates)
            case _:
                return program


@dataclass(frozen=True, slots=True)
class _SharedEngineLeaf:
    leaf: LoweredLeafProgram
    stream_events: dict

    def start(self, engine, name, ready, *, owner=""):
        return self.leaf.start(engine, name, ready, owner=owner, stream_events=self.stream_events)


@dataclass(frozen=True, slots=True, eq=False)
class _LeafRecipe:
    leaf: LoweredLeafProgram
    stream_events: dict
    transport_cut_us: float

    @property
    def native(self):
        return self.leaf.source.execution_kind == "native_peer"

    @property
    def metadata(self):
        return {"launch_count": 0}

    def lower(self, context):
        if self.native:
            return self.leaf.program
        bindings = _StageBindings(context, self.leaf.source.total_work.hccl_bytes)
        source = self.leaf.source
        floor = replace(source.floor, barrier_floor_ms=max(source.floor.barrier_floor_ms,
                                                             self.transport_cut_us / US_PER_MS))
        leaf = replace(self.leaf, source=replace(source, floor=floor), program=bindings.program(self.leaf.program))
        return _SharedEngineLeaf(leaf, self.stream_events)


class _RecipeSelection(Protocol):
    def select(self, op: OpSpec) -> Recipe: ...
    def prepare(self, op: OpSpec, geometry) -> tuple[OpSpec, Recipe]: ...
    def expand(self, ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]: ...


@dataclass(frozen=True, slots=True)
class _ReplayRecipes:
    legacy: _RecipeSelection
    typed_recipes: dict[tuple[int, str], _LeafRecipe]

    def select(self, op):
        replica = dict(op.metadata).get(_REPLAY_REPLICA)
        if replica is not None:
            return self.typed_recipes[replica, op.op_id]
        return self.legacy.select(op)

    def prepare(self, op, geometry):
        replica = dict(op.metadata).get(_REPLAY_REPLICA)
        if replica is not None:
            return op, self.typed_recipes[replica, op.op_id]
        return self.legacy.prepare(op, geometry)

    def expand(self, ops):
        return self.legacy.expand(ops)


def _directed_cuts(case, rewritten, typed):
    cuts = {}
    for entry in rewritten.executable:
        for op in entry.ops:
            key = entry.replica, op.op_id
            if key in typed and op.link_bytes:
                bound = occurrence_transport_bound_ms(parsed=case, op=op, replica=entry.replica)
                if bound is not None:
                    cuts[key] = bound[0] * US_PER_MS
    return cuts


def _mixed_recipes(case, rewritten, kernels, hw, lower):
    lowered = {(op.occurrence_key[0], op.occurrence_key[3]): lower(op, hw) for op in kernels}
    cuts = _directed_cuts(case, rewritten, lowered)
    stream_events = {}
    signals = frozenset(signal.event_id for leaf in lowered.values() if leaf.source.execution_kind != "native_peer"
                        for signal in leaf.source.stream_overlap.signal_events)
    typed_recipes = {
        key: _LeafRecipe(_bind_mixed_streams(leaf, signals), stream_events, cuts.get(key, 0.0))
        for key, leaf in lowered.items()
    }
    return _ReplayRecipes(recipe_book_from_mapping(case.runtime.kernels), typed_recipes), lowered, cuts


def _bind_mixed_streams(leaf, signals):
    overlap = leaf.source.stream_overlap
    waits = tuple(wait for wait in overlap.wait_events if wait.event_id in signals)
    return replace(leaf, source=replace(leaf.source, stream_overlap=replace(overlap, wait_events=waits)))


def _legacy_replay(plan, kernels, case, rewritten, primitives, primitive_table, *, typed=(), lower=None):
    envelope = plan.hardware_env.dispatch_envelope
    if envelope is not None:
        submission = dict(case.runtime.submission)
        if envelope.host_submit_ms:
            submission.setdefault("kernel_launch_ms", envelope.host_submit_ms)
        if envelope.npugraph_issue_ms:
            submission.setdefault("graph_replay_ms", envelope.npugraph_issue_ms)
        case = replace(case, runtime=replace(case.runtime, submission=submission))
    recipes, lowered, cuts = (_mixed_recipes(case, rewritten, typed, plan.hardware_env, lower) if typed else
                              (recipe_book_from_mapping(case.runtime.kernels), {}, {}))
    executable = {
        entry.replica: tuple(
            replace(op, metadata=(*op.metadata, (_REPLAY_REPLICA, entry.replica)))
            if (entry.replica, op.op_id) in lowered else op for op in entry.ops
        ) for entry in rewritten.executable
    }
    external = {dep: 0.0 for ops in executable.values() for op in ops
                for dep in op.deps if dep == "analysis_input"}
    evaluation = EvaluationContext.create(case, recipes, primitives, primitive_table=primitive_table)
    report = graph_costs(
        case, executable, recipes=recipes, primitives=primitives, evaluation=evaluation,
        external_inputs=external, isolated=False, request_views=rewritten.request_views,
        expanded=True, include_submission=True, padded_tokens=rewritten.base.request.step.padded_tokens,
        sequence_layout=rewritten.base.request.step.layout,
    )
    timeline = {(row["replica"], row["op_id"]): row for row in report["timeline"]}
    transports = report["execution"].get("transport_obligations", {})
    rates = {row["resource"]: row["capacity_per_ms"] for row in report["resources"]}
    receipts, dependencies, floors = [], {}, {}
    for kernel in kernels:
        replica, _stage, _rank, op_id = kernel.occurrence_key
        row = timeline.get((replica, op_id))
        if row is None:
            raise ModelingError(f"physical_plan_replay_occurrence_missing:{replica}:{op_id}")
        transport = occurrence_transport_bound_ms(transports.get(row["id"]), resource_rates=rates)
        leaf = lowered.get((replica, op_id))
        receipt = kernel_receipt(kernel, plan.hardware_env, row["ready_ms"] * US_PER_MS,
                                 row["elapsed_ms"] * US_PER_MS, leaf.source if leaf is not None else None,
                                 transport_cut_us=transport[0] * US_PER_MS if transport else cuts.get((replica, op_id)))
        receipts.append(receipt)
        dependencies[row["id"]] = row["predecessors"]
        floors[row["id"]] = receipt.l_star_us
    resource_cut = max((row["capacity_bound_ms"] for row in report["resources"]), default=0.0) * US_PER_MS
    submission = report["execution"]["submission"]
    capture = _capture_summary(kernels, _op_metadata(rewritten), lowered, envelope,
                               graph_replays=submission["graph_replays"])
    exposure = report["exposed_breakdown_basis"]
    wait = exposure.get("causal_wait_ms", {}).get("control_dispatch", 0.0)
    exposed = min(submission["host_service_ms"], max(exposure.get("host_launch_ms", 0.0), wait))
    return _Replay(tuple(receipts), report["duration_ms"] * US_PER_MS, resource_cut,
                   _path_floor(dependencies, floors), frozenset(rank for rank, _ in plan.kernels_by_rank),
                   submission["host_service_ms"] * US_PER_MS, exposed * US_PER_MS, capture)


_AIC_ENGINE_PIPES = frozenset({"cube", "mte1", "mte2_aic", "fixpipe"})
_AIV_ENGINE_PIPES = frozenset({"vector", "mte2_aiv", "mte3", "scalar_store_issue", "gm_hbm_cacheline_128b"})
_AIC_ENGINE_PREFIXES = ("mte1_", "mte2_aic_")
_AIV_ENGINE_PREFIXES = ("mte2_aiv_", "mte3_", "reg_", "ub_", "pipe_", "simt")


def _pipe_units(pipe: str, arch) -> int:
    if pipe in _AIC_ENGINE_PIPES or pipe.startswith(_AIC_ENGINE_PREFIXES):
        return arch.aic_count
    if pipe in _AIV_ENGINE_PIPES or pipe.startswith(_AIV_ENGINE_PREFIXES):
        return arch.aiv_count
    return 1


def _typed_engine_spec(hw, kernels):
    arch = hw.microarch
    rates = {pipe: amount / 1_000 for pipe, amount in arch.pipe_rates_per_s} if arch else {}
    rates.update(cube=1.0, vector=dict(hw.vector_peaks_tflops)["vector"] * 1e9,
                 hbm=hw.hbm_peak_gbps * 1e6, host=1.0)
    if l2_rate := hw.l2_service_bytes_per_s:
        rates["l2"] = l2_rate / 1_000
    peaks = [link_peak_gbps(hw, op.hccl_group) for op in kernels if op.declared_work.hccl_bytes]
    if peaks:
        rates["link"] = min(peaks) * 1e6
    pools = (
        {
            "l1": arch.l1_bytes,
            "l0a": arch.l0a_bytes,
            "l0b": arch.l0b_bytes,
            "l0c": arch.l0c_bytes,
            "ub": arch.ub_bytes,
            "l2": arch.l2_bytes,
            "hbm": hw.installed_hbm_bytes,
            "ssbuffer": arch.l1_bytes,
        }
        if arch
        else {}
    )
    pool_units = (
        {
            "l1": arch.aic_count,
            "l0a": arch.aic_count,
            "l0b": arch.aic_count,
            "l0c": arch.aic_count,
            "ssbuffer": arch.aic_count,
            "ub": arch.aiv_count,
            "l2": 1,
            "hbm": 1,
        }
        if arch
        else {}
    )
    return rates, pools, pool_units


def _typed_engine(hw, kernels):
    arch = hw.microarch
    rates, pools, pool_units = _typed_engine_spec(hw, kernels)
    return Engine(
        (*tuple(Resource(pipe, rate, units=_pipe_units(pipe, arch) if arch else 1) for pipe, rate in rates.items()),
         Resource("host_dispatch", 1.0), Resource("descriptor_issue", 1.0)),
        pools=pools,
        pool_units=pool_units,
    )


def _typed_dependencies(kernels):
    streams, dependencies = {}, {}
    for kernel in kernels:
        replica, stage, rank, op_id = kernel.occurrence_key
        stream = rank, stage, kernel.stream_id
        key = replica, op_id
        predecessors = tuple((replica, dep) for dep in (*kernel.data_deps, *kernel.control_deps))
        dependencies[key] = (*predecessors, streams[stream]) if stream in streams else predecessors
        streams[stream] = key
    return dependencies


def _native_cohort_key(op, leaf, seq):
    peer_ranks = tuple(sorted(leaf.source.native_peer.peer_ranks)) if leaf.source.native_peer else ()
    tier = op.hccl_group.fabric_tier if op.hccl_group else None
    return (peer_ranks, tier, op.abi_binding.implementation_id, op.occurrence_key[1], seq)


def _launch_cohort_group(hw, kernels_by_rank, members, cohort_idx, rank_engines, stream_events, events, event_engines,
                         transport_cuts):
    arch = hw.microarch
    resources, pools, pool_units = [], {}, {}
    rank_rates = {}
    cohort_ranks = sorted({rank for _, rank, _, _ in members})
    for rank in cohort_ranks:
        rates, r_pools, r_pool_units = _typed_engine_spec(hw, kernels_by_rank.get(rank, ()))
        rank_rates[rank] = rates
        for pipe, rate in rates.items():
            resources.append(Resource(f"r{rank}:{pipe}", rate, units=_pipe_units(pipe, arch) if arch else 1))
        if r_pools and not pools:
            pools, pool_units = r_pools, r_pool_units
    cohort_engine = Engine(tuple(resources), pools=pools, pool_units=pool_units)
    launches, ready_events = [], {}
    for key, rank, release, leaf in members:
        protocol = leaf.source.native_peer
        name = f"r{key[0]}:{key[1]}"
        ready = cohort_engine.submit(f"{name}:ready", release=release)
        ready_events[key] = ready
        launches.append({
            "program": leaf.program,
            "name": name,
            "ready": ready,
            "rank_index": protocol.peer_ranks.index(rank),
            "peer_count": len(protocol.peer_ranks),
            **({"payload_packet_bytes": protocol.chunk_bytes} if protocol.queue_trace is not None else {}),
            "resource_names": {pipe: f"r{rank}:{pipe}" for pipe in rank_rates[rank]},
        })
    result = launch_native_cohort(cohort_engine, launches, name_prefix=f"native_cohort:{cohort_idx}",
                                  owner="native_cohort")
    for key, rank, _, leaf in members:
        name = f"r{key[0]}:{key[1]}"
        done = result["parents"][name]
        if bound := transport_cuts.get(key):
            floor = cohort_engine.submit(f"{name}:link_floor", after=(ready_events[key],), latency=bound / US_PER_MS)
            done = cohort_engine.submit(f"{name}:transport_done", after=(done, floor))
        events[key] = rank, ready_events[key], done, leaf.source
        event_engines[key] = cohort_engine
    cohort_engine.advance()
    for key, rank, _, leaf in members:
        name = f"r{key[0]}:{key[1]}"
        _, _, done, _ = events[key]
        for signal in leaf.source.stream_overlap.signal_events:
            promise = stream_events[rank].setdefault(signal.event_id, rank_engines[rank].future(signal.event_id))
            rank_engines[rank].submit(f"{name}:signal:{signal.event_id}", release=done.time,
                                      on_complete=lambda _, ev=promise, eng=rank_engines[rank]: eng.resolve(ev))
    return cohort_engine


def _dispatch_terms(op, source, envelope, submission, *, burst):
    eligibility = op.capture_eligibility or source.lineage.capture
    if op.capture_mode != "eager":
        calibrated = envelope.npugraph_issue_ms if envelope else 0.0
        host = submission.get("graph_replay_ms", eligibility.captured_replay_launch_us / US_PER_MS or calibrated)
        return host, 0.0, 0.0
    calibrated = 0.0
    if envelope is not None:
        calibrated = ((envelope.host_submit_burst_ms or envelope.host_submit_ms)
                      if burst and envelope.task_queue_level != 0 else envelope.host_submit_ms)
    host = submission.get("kernel_launch_ms", eligibility.eager_host_launch_us / US_PER_MS or calibrated)
    if envelope is None or source.floor.dispatch_floor_ms or source.floor.provenance == "p15_dispatch_envelope":
        return host, 0.0, 0.0
    if source.total_work.aicpu_ms:
        return host, 0.0, envelope.aicpu_launch_floor_ms
    interval = 0.0 if envelope.issue_interval_includes_min_kernel else envelope.issue_interval_ms
    first = envelope.aic_first_issue_ms if source.total_work.total_aic_flops else envelope.aiv_first_issue_ms
    return host, interval, max(0.0, first - interval)


def _typed_replay(plan, kernels, lower, *, case=None, rewritten=None):
    hw = plan.hardware_env
    by_key = {(op.occurrence_key[0], op.occurrence_key[3]): op for op in kernels}
    kernels_by_rank = dict(plan.kernels_by_rank)
    dependencies = _typed_dependencies(kernels)
    engines = {rank: _typed_engine(hw, ops) for rank, ops in plan.kernels_by_rank}
    lowered = {key: lower(op, hw) for key, op in by_key.items()}
    metadata = _op_metadata(rewritten)
    zero_views = {(entry.replica, op.op_id) for entry in rewritten.executable for op in entry.ops
                   if is_zero_kernel_view(op)} if rewritten is not None else set()
    envelope = hw.dispatch_envelope
    submission = case.runtime.submission if case is not None else {}
    synchronous = hw.runtime_env is not None and hw.runtime_env.task_queue_level == 0
    updates_by_graph = _graph_task_updates(kernels, metadata, lowered)
    graph_launches, host_tails, dispatch_waits = {}, {}, []
    cuts = _directed_cuts(case, rewritten, lowered) if rewritten is not None else {}
    cohort_expected = defaultdict(int)
    rank_seq = defaultdict(int)
    cohort_key_for = {}
    for key in TopologicalSorter(dependencies).static_order():
        if key not in by_key:
            continue
        leaf = lowered[key]
        if leaf.source.execution_kind == "native_peer":
            op = by_key[key]
            seq_key = (op.occurrence_key[2], op.abi_binding.implementation_id, op.occurrence_key[1])
            seq = rank_seq[seq_key]
            rank_seq[seq_key] += 1
            ckey = _native_cohort_key(op, leaf, seq)
            cohort_key_for[key] = ckey
            cohort_expected[ckey] += 1
    cohort_pending = defaultdict(list)
    cohort_engines = []
    events, event_engines, stream_events = {}, {}, defaultdict(dict)
    for key in TopologicalSorter(dependencies).static_order():
        if key not in by_key:
            if key[1] != "analysis_input":
                raise ModelingError(f"physical_plan_dependency_missing:{key}")
            continue
        op = by_key[key]
        rank = op.occurrence_key[2]
        engine = engines[rank]
        leaf = lowered[key]
        local, release = [], 0.0
        for predecessor in dependencies[key]:
            if predecessor not in events:
                continue
            dep_rank, _, done, _ = events[predecessor]
            if dep_rank == rank and event_engines[predecessor] is engine and leaf.source.execution_kind != "native_peer":
                local.append(done)
            else:
                if done.time is None:
                    event_engines[predecessor].advance(until=(done,))
                release = max(release, done.time)
        name = f"r{key[0]}:{key[1]}"
        data_ready = engine.submit(f"{name}:data_ready", after=tuple(local), release=release)
        ready = data_ready
        if key not in zero_views and op.family != "barrier":
            group = _capture_group(op, metadata.get(key, {})) if op.capture_mode != "eager" else None
            issued = graph_launches.get(group)
            if issued is None:
                previous = host_tails.get(rank)
                host, interval, first = _dispatch_terms(op, leaf.source, envelope, submission, burst=previous is not None)
                if envelope is not None and group is not None:
                    host += updates_by_graph.get(group, 0) * envelope.mutable_task_update_ms
                after = (() if previous is None else (previous,)) + ((data_ready,) if synchronous else ())
                submitted = engine.submit(f"{name}:host_submit", {"host_dispatch": host}, after=after)
                host_tails[rank] = submitted
                issued = engine.submit(f"{name}:descriptor_issue", {"descriptor_issue": interval}, after=(submitted,))
                if first:
                    issued = engine.submit(f"{name}:first_issue", after=(issued,), latency=first)
                if group is not None:
                    graph_launches[group] = issued
            ready = engine.submit(f"{name}:ready", after=(data_ready, issued))
            dispatch_waits.append((data_ready, ready))
        if leaf.source.execution_kind == "native_peer":
            if ready.time is None:
                engine.advance(until=(ready,))
            ckey = cohort_key_for[key]
            cohort_pending[ckey].append((key, rank, ready.time, leaf))
            if len(cohort_pending[ckey]) == cohort_expected[ckey]:
                cohort_engines.append(_launch_cohort_group(
                    hw, kernels_by_rank, cohort_pending.pop(ckey), len(cohort_engines),
                    engines, stream_events, events, event_engines, cuts,
                ))
            continue
        done = leaf.start(engine, name, ready, owner=name, stream_events=stream_events[rank])
        if bound := cuts.get(key):
            floor = engine.submit(f"{name}:link_floor", after=(ready,), latency=bound / US_PER_MS)
            done = engine.submit(f"{name}:transport_done", after=(done, floor))
        events[key] = rank, ready, done, leaf.source
        event_engines[key] = engine
    for engine in engines.values():
        engine.advance()
    receipts = tuple(kernel_receipt(by_key[key], hw, ready.time * US_PER_MS,
                                    (done.time - ready.time) * US_PER_MS, source, transport_cut_us=cuts.get(key))
                     for key, (_, ready, done, source) in events.items())
    duration = max((done.time for _, _, done, _ in events.values()), default=0.0) * US_PER_MS
    all_engines = (*engines.values(), *cohort_engines)
    serviced_cut = max((work / engine.resources[pipe].rate * US_PER_MS for engine in all_engines
                        for pipe, work in engine.serviced.items()), default=0.0)
    scalar = frozenset(rank for rank, _, _, source in events.values() if source.hbm_bus_policy == "legacy_scalar")
    by_rank = defaultdict(list)
    for receipt in receipts:
        by_rank[receipt.occurrence_key[2]].append(receipt)
    coupled_hbm = max((die_coupled_hbm_us(ops, hw, scalar=rank in scalar) for rank, ops in by_rank.items()),
                      default=0.0)
    resource_cut = max(serviced_cut, coupled_hbm)
    floors = dict(zip(events, (receipt.l_star_us for receipt in receipts), strict=True))
    work = tuple((ready.time, done.time) for _, ready, done, _ in events.values())
    waits = tuple((start.time, end.time) for start, end in dispatch_waits)
    exposed = max(0.0, _union((*work, *waits)) - _union(work))
    host_work = sum(engine.serviced.get("host_dispatch", 0.0) for engine in engines.values())
    return _Replay(receipts, duration, resource_cut, _path_floor(dependencies, floors), scalar,
                   host_work * US_PER_MS, exposed * US_PER_MS,
                   _capture_summary(kernels, metadata, lowered, envelope, graph_replays=len(graph_launches)))


def _feature_receipt(plan, receipts, logical_ids):
    feature_plan = plan.feature_plan
    if feature_plan is None:
        return None
    evaluated = {receipt.occurrence_key: receipt for receipt in receipts}
    evidence = defaultdict(list)
    for _, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            receipt = evaluated[kernel.occurrence_key]
            flags = set(kernel.feature_lineage_ids) | receipt.active_feature_flags
            if kernel.capture_mode != "eager":
                flags.add("aclgraph_decode_capture")
            for feature in sorted(flags & feature_plan.enabled_feature_ids):
                evidence[feature].append(kernel)
    entries = []
    for feature in feature_plan.features:
        kernels = evidence[feature.feature_id]
        removed = {(kernel.occurrence_key[0], old) for kernel in kernels for old in kernel.source_logical_ids
                   if old != kernel.occurrence_key[3] and (kernel.occurrence_key[0], old) in logical_ids}
        added = sum((kernel.occurrence_key[0], kernel.occurrence_key[3]) not in logical_ids for kernel in kernels)
        entries.append(FeatureExecutionEntry(
            feature.feature_id, feature.state, bool(kernels), tuple(kernel.occurrence_key for kernel in kernels),
            len(removed), added, len(kernels) - added,
            "no_executed_occurrence" if feature.state == "enabled" and not kernels else None,
        ))
    return FeatureExecutionReceipt(feature_plan.feature_plan_sha256, feature_plan.stack_id, feature_plan.feature_track,
                                   feature_plan.phase, feature_plan.role, tuple(entries))


def evaluate_plan(plan, graph, case, rewritten, scope, *, primitives, primitive_table, registry, lower):
    kernels = tuple(kernel for _, planned in plan.kernels_by_rank for kernel in planned)
    registered = {key for descriptor in registry.descriptors() for key in descriptor.owned_implementation_ids}
    typed = tuple(kernel for kernel in kernels if kernel.abi_binding.implementation_id in registered)
    replay = (_typed_replay(plan, kernels, lower, case=case, rewritten=rewritten) if typed and len(typed) == len(kernels)
              else _legacy_replay(plan, kernels, case, rewritten, primitives, primitive_table, typed=typed, lower=lower))
    duration = replay.duration_us
    prefill = sum(view.logical_q_len for requests in rewritten.request_views.values()
                  for view in requests if view.phase == "prefill" and not view.padding)
    decode_count = sum(view.phase == "decode" and not view.padding
                       for requests in rewritten.request_views.values() for view in requests)
    accepted = float(graph.speculative.accepted_tokens_expected)
    committed = decode_count * accepted
    seconds_per_fleet = duration / 1e6 * graph.parallel.world_size
    summary = StepSummaryMetrics(
        duration, 0.0, 0.0, 0.0, 0.0, 0.0, prefill + committed,
        ratio(duration / US_PER_MS, accepted) if decode_count else None,
        duration / US_PER_MS if prefill else None,
        ratio(prefill, seconds_per_fleet), ratio(committed, seconds_per_fleet),
        host_dispatch_work_us=replay.host_dispatch_work_us, exposed_host_bubble_us=replay.exposed_host_bubble_us,
    )
    logical_ids = {(replica, node.op_id) for replica, nodes in graph.nodes_by_rank for node in nodes}
    return EvaluatedOriginReceipt(
        plan.physical_plan_sha256, plan.hardware_env, scope, replay.kernels,
        _memory(case, graph, plan, rewritten.request_views),
        step_roofline(summary, replay.kernels, plan.hardware_env, scalar_ranks=replay.scalar_ranks,
                      resource_cut_us=replay.resource_cut_us, critical_path_us=replay.critical_path_us),
        None, replay.capture, _feature_receipt(plan, replay.kernels, logical_ids),
    )
