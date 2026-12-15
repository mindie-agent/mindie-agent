# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed pair catalog for Sim conservation and Stage E math fuzzing."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from itertools import product
from math import ceil, isclose
from traceback import format_exc
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.comm_group_algebra import (
    RankLatticeSpec,
    dcp_axis_factors,
    map_groups_to_physical,
)
from mindie_agent.sim.ir.leaf_specs import AicpuCommKernelSpec, CollectiveKernelSpec
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.pd_connector import PDConnector, PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.prediction.runtime.ledger import Ledger
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.stack_contracts import PdKvTransferSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation
from mindie_agent.sim.schema.workload import RequestView

OFFLOAD_INACTIVE_REQUEST = "inactive"
OFFLOAD_COLD_FIRST_DECODE = "cold_first_decode"
OFFLOAD_STEADY_LONG_DECODE = "steady_long_decode"


def _classify_decode_requests(
    views: tuple[RequestView, ...],
    *,
    topk_buffer_size: int,
    topk_width: int,
    block_size: int,
    kv_row_bytes: int,
    miss_rate: Fraction,
    slot_ready_by_request: dict[str, bool],
    slot_residency_by_request: dict[str, float] | None,
) -> dict[str, dict[str, dict[str, object]]]:
    """Classify sparse KV offload decode requests into inactive/cold/steady H2D byte laws."""
    del block_size, slot_residency_by_request
    per_request: dict[str, dict[str, object]] = {}
    for view in views:
        if view.context < topk_buffer_size:
            state = OFFLOAD_INACTIVE_REQUEST
            miss_bytes = 0
        elif not slot_ready_by_request.get(view.request_id, False):
            state = OFFLOAD_COLD_FIRST_DECODE
            miss_bytes = topk_width * kv_row_bytes
        else:
            state = OFFLOAD_STEADY_LONG_DECODE
            miss_bytes = min(topk_width, view.q_len * ceil(topk_width * miss_rate)) * kv_row_bytes
        per_request[view.request_id] = {
            "request_state": state,
            "miss_h2d_bytes": miss_bytes,
        }
    return {"per_request_offload": per_request}

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import (
        EvaluatedOriginReceipt,
        ObsWallTiming,
        StepSummaryMetrics,
    )
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.prediction.runtime.contracts import Event
    from scripts.ci.fuzz_sim_conservation import Config


@dataclass(frozen=True, slots=True)
class MathFuzzPair:
    pair_id: str
    suite: Literal["conservation", "stage_e"]
    reference: str
    comparison: str
    relation: Literal["equal", "bounded"]
    quantity: str


CONSERVATION_PAIRS: tuple[MathFuzzPair, ...] = (
    MathFuzzPair("operator-floor", "conservation", "operator lower bound",
                 "Origin operator duration", "bounded", "nanoseconds"),
    MathFuzzPair("stage-resident-hbm", "conservation", "evaluated per-die ledger",
                 "Origin stage budget", "equal", "HBM bytes by component"),
    MathFuzzPair("export-step-span", "conservation", "Origin step receipt",
                 "exported step duration", "equal", "nanoseconds"),
    MathFuzzPair("dp-local-batch", "conservation", "sealed replica request assignment",
                 "rank-local attention geometry", "equal", "active sequences"),
)

STAGE_E_PAIRS: tuple[MathFuzzPair, ...] = (
    MathFuzzPair("collective-payload", "stage_e", "collective transfer plan",
                 "evaluated collective payload", "equal", "directed link bytes"),
    MathFuzzPair("leaf-resource-floor", "stage_e", "leaf resource lower bound",
                 "evaluated leaf latency", "bounded", "nanoseconds"),
)


@dataclass(frozen=True, slots=True)
class MathFuzzLaw:
    law_id: Literal["6", "7", "8", "9"]
    name: str


MATH_FUZZ_LAWS = (
    MathFuzzLaw("6", "subgraph-conservation"),
    MathFuzzLaw("7", "comm-group-algebra"),
    MathFuzzLaw("8", "zero-leak-and-spec-bounds"),
)
PAIR_1 = MathFuzzPair(
    "pair-1", "stage_e", "explicitly disabled shared-expert overlap",
    "disabled with poisoned legacy aliases", "equal", "step span ns, link bytes, HBM bytes",
)
METAMORPHIC_PAIRS = (PAIR_1,)
SERVING_MATH_LAW = MathFuzzLaw("9", "host-wall-complement-conservation")
SERVING_PAIRS = (
    MathFuzzPair("pair-2", "stage_e", "PD directed cut and source reuse fences",
                 "Mooncake V1 and V2 handoff", "bounded", "service and generation release times"),
    MathFuzzPair("pair-3", "stage_e", "short, cold and steady sparse offload byte law",
                 "observed tier payload by readiness and miss rate", "equal", "H2D bytes"),
    MathFuzzPair("pair-4", "stage_e", "target rows and per-token cycle bounds",
                 "varying draft proposal widths and acceptance", "bounded", "verify rows and TPOT"),
)
MATH_FUZZ_WITNESS_SCHEMA = "mindie-sim.math-fuzz-witness/1"
_SHARED_OVERLAP_FEATURE = "shared_expert_multistream_overlap"


@dataclass(frozen=True, slots=True)
class Violation:
    law_id: str
    root_signature: str
    detail: str


def check_host_wall(timing: ObsWallTiming) -> Iterator[Violation]:
    stamps = (timing.s_ns, timing.a_ns, timing.b_ns, timing.w_ns)
    if any(type(stamp) is not int for stamp in stamps) or not 0 <= stamps[0] <= stamps[1] <= stamps[2] <= stamps[3]:
        yield Violation("9", "invalid-wall-endpoints", repr(stamps))
    exposed = (timing.host_dispatch_work_exposed_ns, timing.stars_uncovered_issue_ns,
               timing.stream_sync_edges_ns, timing.d2h_barriers_ns, timing.uncovered_gap_ns)
    complement = timing.a_ns - timing.s_ns + timing.w_ns - timing.b_ns
    if min(exposed) < 0 or sum(exposed) != complement:
        yield Violation("9", "wall-complement-mismatch", f"{exposed=} {complement=}")


def check_pd_pair(config: Config) -> Iterator[Violation]:
    for spec in (
        PdKvTransferSpec("blocking", protocol="v1", transport_path="roce", release_policy="delayed_free"),
        PdKvTransferSpec("blocking", protocol="v2", transport_path="ubmem"),
    ):
        yield from _check_pd_arm(config.seq_len * config.tp, spec)


def _check_pd_arm(payload: int, spec: PdKvTransferSpec) -> Iterator[Violation]:
    startup_ms = 1
    cut_ms = payload / 64
    connector = PDConnector({"bytes_per_s": 64_000, "hop_startup_us": 1000 * startup_ms}, transfer_spec=spec)
    engine = Engine(())
    ready = engine.submit("source_ready")
    policy = engine.submit("policy_eligible", release=startup_ms + cut_ms)
    reader = engine.submit("last_reader", release=startup_ms + cut_ms + 2)
    safe = engine.future("protocol_safe")
    releases: dict[int, Event] = {}

    def submit(generation: int) -> Event:
        return connector.submit_handoff(
            engine, PDHandoff.build(str(generation), (
                PDTransfer(0, 1, payload, source_storage="slot", source_version=generation),
            )),
            source_ready_by_rank={0: ready}, destination_ready_by_rank={1: ready},
            source_last_use_by_rank={0: reader}, source_releases_out=releases,
            source_ack_by_rank={0: safe} if spec.protocol == "v2" else None,
            source_quiesced_by_rank={0: safe} if spec.protocol == "v1" else None,
            source_policy_eligible_by_rank={0: policy} if spec.protocol == "v1" else None,
        )

    complete = submit(1)
    engine.advance(until=(policy,))
    released = releases[0]
    if released.done or safe.done:
        yield Violation("pair-2", "source-release-before-protocol-or-reader", repr(spec))
    try:
        submit(2)
    except ModelingError as exc:
        if str(exc) != "pd_source_reuse_before_free:2":
            raise
    else:
        yield Violation("pair-2", "source-reuse-before-release", repr(spec))
        return
    engine.resolve(safe)
    engine.advance(until=(released,))
    if released.time != reader.time or released.time is None:
        yield Violation("pair-2", "source-release-fence-mismatch", repr(spec))
    start = connector.handoff_start_ms("1")
    bound = connector.handoff_service_bound_ms("1")
    if start is None or bound is None or complete.time is None:
        yield Violation("pair-2", "missing-directed-cut-evidence", repr(spec))
    else:
        observed = complete.time - start
        if not (isclose(start, startup_ms) and isclose(bound, cut_ms) and isclose(observed, cut_ms)):
            yield Violation("pair-2", "directed-cut-or-startup-mismatch", f"{start=} {bound=} {observed=} {cut_ms=}")
    domain = Ledger.domains(engine)["pd:prefill"]
    epoch = domain.epoch
    submit(2)
    if domain.epoch <= epoch:
        yield Violation("pair-2", "source-reuse-epoch-did-not-advance", repr(spec))
    engine.advance()
    iteration = ScheduledIteration(
        0, 0, released, 0, "decode", 1, 1, EMPTY_SLOT, "none", 0, {},
        complete, {}, {}, host_submits=((0, 0, ready),),
    )
    yield from check_host_wall(iteration.obs_wall)


def check_sparse_pair(config: Config) -> Iterator[Violation]:
    rows = config.seq_len
    queries = config.local_batch
    row_bytes = 8 * config.tp
    views = tuple(RequestView(name, queries, context, True, "decode") for name, context in (
        ("short", rows - 1), ("cold", rows), ("steady", rows),
    ))
    for rate in (Fraction(0), Fraction(7, 100), Fraction(1)):
        result = _classify_decode_requests(
            views, topk_buffer_size=rows, topk_width=rows, block_size=1, kv_row_bytes=row_bytes,
            miss_rate=rate, slot_ready_by_request={"cold": False, "steady": True}, slot_residency_by_request=None,
        )
        for view, state, expected in zip(views, (
            OFFLOAD_INACTIVE_REQUEST, OFFLOAD_COLD_FIRST_DECODE, OFFLOAD_STEADY_LONG_DECODE,
        ), (0, rows * row_bytes, min(rows, queries * ceil(rows * rate)) * row_bytes), strict=True):
            actual = result["per_request_offload"][view.request_id]
            if (actual["request_state"], actual["miss_h2d_bytes"]) != (state, expected):
                yield Violation("pair-3", f"{view.request_id}/sparse-offload-bytes",
                                f"{rate=}, expected {(state, expected)}, observed {actual}")


def check_speculative_pair(config: Config) -> Iterator[Violation]:
    widths: list[int] = []
    for proposals in range(max(config.proposals, 2) + 1):
        verify = RequestView("verify", 1, config.seq_len, True, "decode", draft_proposal_tokens=proposals)
        widths.append(verify.verify_query_len)
        cycle_ns = config.seq_len * config.local_batch
        for accepted in {0, min(proposals, config.accepted), proposals}:
            pmf = tuple(float(count == accepted) for count in range(proposals + 1))
            spec = SpeculativeSpec(proposals, accepted_distribution=Slot.of(pmf))
            tpot = cycle_ns / spec.expected_committed_tokens()
            if tpot != cycle_ns / (accepted + 1) or not cycle_ns / (proposals + 1) <= tpot <= cycle_ns:
                yield Violation("pair-4", "speculative-cycle-tpot", f"{proposals=} {accepted=} {tpot=}")
    if widths != list(range(1, len(widths) + 1)):
        yield Violation("pair-4", "verify-row-monotonicity", repr(widths))


def check_speculative_cycle(config: Config, summary: StepSummaryMetrics) -> Iterator[Violation]:
    if config.phase != "decode":
        return
    if summary.tpot_ms.status != "present":
        yield Violation("pair-4", "missing-cycle-tpot", repr(summary.tpot_ms))
        return
    cycle_ms = summary.step_span_us / 1000
    expected = cycle_ms / (config.accepted + 1)
    observed = summary.tpot_ms.value
    if not isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-12):
        yield Violation("pair-4", "origin-cycle-tpot-mismatch", f"{observed=} {expected=}")


def check_subgraph_conservation(
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt,
) -> Iterator[Violation]:
    try:
        plan.validate_executable_abis()
    except ModelingError as exc:
        yield Violation("6", str(exc).partition(":")[0], str(exc))
    conservation = receipt.subgraph_conservation
    if not conservation.present:
        yield Violation("6", "missing-subgraph-conservation", "Evaluation omitted the subgraph receipt")
        return
    if plan.subgraph_demand.present and conservation.value.demand_ledger_sha256 != plan.subgraph_demand.value.ledger_sha256:
        yield Violation("6", "subgraph-demand-digest-mismatch", "Receipt references a different subgraph demand ledger")
    for finding in conservation.value.violations:
        yield Violation("6", finding.code, repr(finding))


def check_comm_group_algebra(lattice: RankLatticeSpec, plan: PhysicalKernelPlan) -> Iterator[Violation]:
    order = ("tp", "pcp", "pp", "dp")
    if lattice.rank_grid_order != order:
        yield Violation("7", "noncanonical-rank-grid-order", repr(lattice.rank_grid_order))
    stride = 1
    for axis, width in zip((*order, "external_dp"),
                           (lattice.tp, lattice.pcp, lattice.pp, lattice.dp, lattice.external_dp), strict=True):
        expected = tuple(tuple(range(base, base + stride * width, stride))
                         for base in range(lattice.world_size) if base // stride % width == 0)
        actual = lattice.partition_fibers((axis,))
        if actual != expected:
            yield Violation("7", "unordered-rank-fiber", f"{axis}: {actual} != {expected}")
        stride *= width
    placement = plan.execution_envelope.value.placement_physics
    stage_ranks = dict(placement.stage_ranks)
    physical = tuple(rank for owner in sorted(stage_ranks) for rank in stage_ranks[owner])
    fibers = {axis: map_groups_to_physical(lattice.partition_fibers((axis,)), physical) for axis in order}
    parallel = plan.replay_context.value.parallel
    rank_table = parallel.rank_table or None
    fibers["ep"] = lattice.ep_groups(physical, rank_table=rank_table)
    fibers["etp"] = lattice.expert_tp_groups(physical, rank_table=rank_table)
    fibers["cp"] = fibers["dcp"] = lattice.dcp_groups(physical)
    pcp_span, tp_span, dp_span = dcp_axis_factors(lattice.dcp, pcp=lattice.pcp, tp=lattice.tp)
    for axis, widths in (
        ("dcp_tp", (1, tp_span, 1)), ("dcp_pcp", (pcp_span, 1, 1)),
        ("dcp_dp", (1, 1, dp_span)), ("dcp_a2a", (1, tp_span, dp_span)),
    ):
        blocks: dict[tuple[int, ...], list[int]] = {}
        for logical, rank in enumerate(physical):
            coords = lattice.logical_rank_to_coord(logical)
            key = (coords["external_dp"], coords["pp"], coords["pcp"] // widths[0],
                   coords["tp"] // widths[1], coords["dp"] // widths[2])
            blocks.setdefault(key, []).append(rank)
        fibers[axis] = tuple(tuple(block) for block in blocks.values())
    fibers["sp"] = fibers["tp"]
    for rank, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            if not kernel.hccl_group.present:
                if isinstance(kernel.spec, (CollectiveKernelSpec, AicpuCommKernelSpec)):
                    yield Violation("7", "missing-hccl-group", repr(kernel.occurrence_key))
                continue
            ranks = kernel.hccl_group.value.ranks
            if rank not in ranks or len(set(ranks)) != len(ranks):
                yield Violation("7", "invalid-hccl-group-membership", f"{kernel.occurrence_key}: {ranks}")
                continue
            spec = kernel.spec
            axis = spec.comm_axis if isinstance(spec, (CollectiveKernelSpec, AicpuCommKernelSpec)) else (
                kernel.hccl_group.value.group_id.partition(":")[0]
            )
            semantics = next(iter(kernel.semantics.entries), None)
            if axis == "pp" and kernel.family == "pp_p2p":
                replica, stage, _, _ = kernel.occurrence_key
                peers = stage_ranks[replica, stage + 1]
                expected = tuple(zip(stage_ranks[replica, stage], peers, strict=True))
            elif axis in fibers:
                expected = fibers[axis]
            elif isinstance(spec, AicpuCommKernelSpec) and spec.group_ranks:
                expected = (spec.group_ranks,)
            elif isinstance(semantics, CollectiveSemantics):
                expected = (semantics.ordered_group_ranks,)
            else:
                continue
            owned = tuple(group for group in expected if rank in group)
            if ranks not in owned:
                yield Violation("7", "hccl-group-fiber-mismatch", f"{kernel.occurrence_key}: {ranks} != {owned}")


def check_spec_bounds(spec: SpeculativeSpec) -> Iterator[Violation]:
    if spec.draft_len > 0:
        committed = spec.expected_committed_tokens()
        if not 1.0 <= committed <= spec.draft_len + 1.0:
            yield Violation("8", "speculative-commitment-out-of-bounds", f"{spec.draft_len=}, {committed=}")
        if spec.accepted_distribution.present:
            pmf = spec.accepted_distribution.value
            expected = 1.0 + sum(index * mass for index, mass in enumerate(pmf)) / sum(pmf)
            if abs(committed - expected) > 1e-12:
                yield Violation("8", "speculative-pmf-expectation-mismatch", f"{committed=} != {expected=}")


def check_zero_leak(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt) -> Iterator[Violation]:
    if not plan.feature_plan.present or not receipt.feature_receipt.present:
        yield Violation("8", "missing-feature-evidence", "Evaluation requires a feature plan and receipt")
        return
    disabled = plan.feature_plan.value.disabled_feature_ids
    shared_streams = {"shared_stream", "compute_shared_expert"}
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    for _, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            row = evaluated.get(kernel.occurrence_key)
            if row is None:
                yield Violation("8", "missing-evaluated-kernel", repr(kernel.occurrence_key))
                continue
            lineage = set(kernel.feature_lineage_ids).union(row.active_feature_flags)
            if ("multistream_overlap_shared_expert" in lineage or
                    (kernel.stream_overlap.present and kernel.stream_overlap.value.stream_domain in shared_streams)):
                lineage.add(_SHARED_OVERLAP_FEATURE)
            if (plan.feature_plan.value.phase == "decode" and row.capture_lineage.present
                    and row.capture_lineage.value.capture.effective_capture_mode != "eager"):
                lineage.add("aclgraph_decode_capture")
            for feature in sorted(lineage & disabled):
                yield Violation("8", f"disabled-feature-leak/{feature}", repr(kernel.occurrence_key))
    for entry in receipt.feature_receipt.value.entries:
        if entry.feature_id in disabled and (entry.executed or entry.evidence_op_keys):
            yield Violation("8", f"disabled-feature-leak/{entry.feature_id}", repr(entry))


@dataclass(frozen=True, slots=True)
class PairMetrics:
    step_span_ns: int
    link_bytes: int
    hbm_bytes: int

    @classmethod
    def from_receipt(cls, receipt: EvaluatedOriginReceipt) -> PairMetrics:
        return cls(receipt.summary.step_span_ns, sum(row.link_bytes for row in receipt.kernels),
                   sum(row.hbm_total_bytes for row in receipt.kernels))


@dataclass(frozen=True, slots=True)
class PairViolation:
    root_signature: str
    detail: str
    pair_id: Literal["pair-1"] = "pair-1"

    @property
    def signature(self) -> tuple[str, str]:
        return self.pair_id, self.root_signature


@dataclass(frozen=True, slots=True)
class PairResult:
    delta: PairMetrics | None
    violations: tuple[PairViolation, ...] = ()


def compare_pair_metrics(left: PairMetrics, right: PairMetrics) -> PairResult:
    delta = PairMetrics(right.step_span_ns - left.step_span_ns, right.link_bytes - left.link_bytes,
                        right.hbm_bytes - left.hbm_bytes)
    return PairResult(delta, tuple(
        PairViolation(f"delta/{quantity}", f"{quantity} delta: {difference}")
        for quantity, difference in (
            ("step_span_ns", delta.step_span_ns), ("link_bytes", delta.link_bytes), ("hbm_bytes", delta.hbm_bytes),
        ) if difference
    ))


def evaluate_pair_arm(config: Config, *, poisoned: bool) -> OriginStepEvaluation:
    _, _, step = config.evaluate_step(shared_expert_overlap=False, poisoned_legacy_overlap=poisoned)
    if not isinstance(step, OriginStepEvaluation):
        raise ModelingError("pair_requires_origin_step")
    return step


@dataclass(frozen=True, slots=True)
class _PairArm:
    metrics: PairMetrics | None
    violations: tuple[PairViolation, ...]


def _assess_pair_arm(config: Config, poisoned: bool) -> _PairArm:
    from scripts.ci.fuzz_sim_conservation import RECORDED_ERRORS

    arm = "right" if poisoned else "left"
    try:
        step = evaluate_pair_arm(config, poisoned=poisoned)
    except RECORDED_ERRORS as exc:
        context = str(exc).split(":", 2)
        cause = exc.__cause__
        if cause is not None:
            reason = f"{context[0]}/{str(cause).partition(':')[0]}"
        else:
            reason = "/".join(context[:2] if context[0] == "subgraph_conservation_violation" else context[:1])
        return _PairArm(None, (PairViolation(f"{arm}/evaluation/{type(exc).__name__}/{reason}", format_exc()),))
    receipt = step.evaluated_origin
    features = step.physical_plan.feature_plan
    violations: list[PairViolation] = []
    if not features.present or _SHARED_OVERLAP_FEATURE not in features.value.disabled_feature_ids:
        violations.append(PairViolation(f"{arm}/shared-expert-overlap-not-disabled",
                                        "Explicitly disabled shared-expert overlap must stay disabled"))
    violations.extend(PairViolation(f"{arm}/{finding.root_signature}", finding.detail)
                      for finding in check_zero_leak(step.physical_plan, receipt))
    return _PairArm(PairMetrics.from_receipt(receipt), tuple(violations))


def _compare_pair_arms(left: _PairArm, right: _PairArm) -> PairResult:
    violations = (*left.violations, *right.violations)
    if left.metrics is None or right.metrics is None:
        return PairResult(None, violations)
    comparison = compare_pair_metrics(left.metrics, right.metrics)
    return PairResult(comparison.delta, (*violations, *comparison.violations))


def evaluate_pair(left: Config, right: Config) -> PairResult:
    return _compare_pair_arms(_assess_pair_arm(left, False), _assess_pair_arm(right, True))


@dataclass(frozen=True, slots=True)
class MathFuzzWitness:
    violation: PairViolation
    original_left: Config
    original_right: Config
    minimized_left: Config
    minimized_right: Config
    reproducer: str
    schema: Literal["mindie-sim.math-fuzz-witness/1"] = field(init=False, default=MATH_FUZZ_WITNESS_SCHEMA)


def joint_shrink_configs(left: Config, right: Config, violation: PairViolation) -> tuple[Config, Config]:
    """Find a fixed point of ordered, monotone reductions of the two arms."""
    from scripts.ci.fuzz_sim_conservation import reductions, valid_reduction

    assess_arm = cache(_assess_pair_arm)
    matched_geometry = left == right
    visited = {(left, right)}
    while True:
        left_moves = tuple(move for move in reductions(left, "pair-1", joint_first=False)
                           if move != left and valid_reduction(move))
        right_moves = left_moves if matched_geometry else tuple(
            move for move in reductions(right, "pair-1", joint_first=False) if move != right and valid_reduction(move)
        )
        candidates = (zip(left_moves, right_moves, strict=True) if matched_geometry else
                      product((*left_moves, left), (*right_moves, right)))
        for candidate in candidates:
            if candidate in visited:
                continue
            visited.add(candidate)
            result = _compare_pair_arms(assess_arm(candidate[0], False), assess_arm(candidate[1], True))
            if any(item.signature == violation.signature for item in result.violations):
                left, right = candidate
                break
        else:
            return left, right


def shrink_pair_failure(left: Config, right: Config, violation: PairViolation) -> MathFuzzWitness:
    smaller_left, smaller_right = joint_shrink_configs(left, right, violation)
    reproducer = (
        "# Run from the checkout root with Python 3.11 or newer.\n"
        "import sys\nfrom pathlib import Path\n\n"
        "sys.path.insert(0, str(Path.cwd()))\n"
        "from scripts.ci.fuzz_sim_conservation import Config\n"
        "from scripts.ci.sim.math_fuzz_pairs import evaluate_pair\n\n"
        f"result = evaluate_pair({smaller_left!r}, {smaller_right!r})\n"
        f"signature = {violation.signature!r}\n"
        "match = next((item for item in result.violations if item.signature == signature), None)\n"
        "assert match is not None, result\n"
        "print(match.detail)\n"
    )
    return MathFuzzWitness(violation, left, right, smaller_left, smaller_right, reproducer)
