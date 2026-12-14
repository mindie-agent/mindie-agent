# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Conservation and seeded execution regressions for the 5C2 offload path."""

import gc
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, StoragePoolId
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import BounceBufferLease, MemoryPoolTier, OneHopDirectDma
from mindie_agent.sim.prediction.collectives.ports import RootComplexKey
from mindie_agent.sim.prediction.frontend.iteration import LogicalIterationWork
from mindie_agent.sim.prediction.offload import (
    OffloadPolicy,
    StateAccess,
    offload_resources,
    project_state_tiers,
    release_offload_access,
    schedule_expert_layer_offload,
    schedule_kv_layer_offload,
    schedule_kv_layer_writeback,
)
from mindie_agent.sim.prediction.offload.events import _access_registry
from mindie_agent.sim.prediction.offload.policy import (
    _IntervalAttempt,
    _RouteHop,
    _submit_tier_transfer,
    _validate_offload_route,
)
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def moe_case():
    return parse_case(compose_case(
        "qwen3-30b-a3b", "Ascend950DT_9582", dp=1, tp=1, ep=1,
        prompt_tokens=512, output_tokens=32, concurrency=1,
    ))


def _execution(case, policy, *, slow_rc=False):
    rows = offload_resources(policy, "test:", 1, 2)
    if slow_rc:
        rows = [replace(row, rate=4) if row.name == "test:pcie_rc:h2d" else row for row in rows]
    engine = Engine((*rows, Resource("hbm0", 32, "bytes"), Resource("hbm1", 32, "bytes")), trace_limit=512)
    return SimpleNamespace(
        case=case, engine=engine, namespace="test:", offload_policy=policy, stage_dies={},
        stage_names={(0, 0): {"hbm": "hbm0"}, (0, 1): {"hbm": "hbm1"}},
    )


def _policy(**options):
    return replace(OffloadPolicy(
        ddr_bw_gbps=0.000032, ddr_bw_util=1, ddr_latency_us=0,
        ssd_bw_gbps=0.000032, ssd_bw_util=1, ssd_latency_us=0,
    ), **options)


def _work():
    return LogicalIterationWork(
        (), IterationPlan((RequestView("req", 1, 8, True, "decode"),)), 1, 1, 1, EMPTY_SLOT, "decode", "test",
    )


def _access(name, direction, *, span=((0, 4),), payload=4):
    return StateAccess(
        name, name, "req", 0, 0, direction, storage="kv", span=span, bytes=payload,
    )


@pytest.mark.parametrize(("tier", "hops"), ((HOST_DRAM, 1), (SSD_NVME, 2)))
@pytest.mark.parametrize("direction", ("h2d", "d2h"))
def test_kv_bills_materialized_hop_endpoints(moe_case, tier, hops, direction):
    policy = _policy(kvc_ddr_ratio=int(tier == HOST_DRAM), kvc_ssd_ratio=int(tier == SSD_NVME))
    execution = _execution(moe_case, policy)
    engine = execution.engine
    ready = engine.submit("ready")
    work = _work()
    if direction == "h2d":
        done, = schedule_kv_layer_offload(
            execution, "copy", 0, 0, 0, work, ready, (), {},
            state_accesses=(_access("load", "read"),),
        )
    else:
        done, = schedule_kv_layer_writeback(
            execution, "copy", 0, 0, 0, work, ready, state_accesses=(_access("store", "write"),),
        )
    engine.advance()
    h2d = engine.serviced["test:offload_ddr_h2d@r0:s0"]
    d2h = engine.serviced["test:offload_ddr_d2h@r0:s0"]
    assert ((h2d, d2h) if hops == 2 else (h2d + d2h,)) == (4,) * hops
    assert h2d + d2h + engine.serviced["test:offload_ssd@r0:s0"] + engine.serviced["hbm0"] == 2 * hops * 4
    assert done.done
    if hops == 2:
        assert done.name.endswith(":publish")
        pool, = (name for name in engine.pools if "offload_bounce" in name)
        assert engine.peak_allocated[pool] > 0
        assert engine.allocated[pool] == 0


def test_bounce_slot_stays_live_through_outgoing_hop(moe_case):
    lease = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 1, 4096, Slot.of(HOST_DRAM))
    execution = _execution(moe_case, _policy(kvc_ssd_ratio=1, bounce_buffer_leases=(lease,)))
    engine = execution.engine
    ready = engine.submit("ready")
    done = tuple(
        _submit_tier_transfer(execution, f"batch{stage}", 0, stage, None, 4097, SSD_NVME, "h2d", (ready,))
        for stage in range(2)
    )
    engine.advance()
    hops = [row for row in engine.trace if row["task"].endswith((":hop0", ":hop1"))]
    assert [row["task"][-4:] for row in hops] == ["hop0", "hop1"] * 4
    pool = "test:offload_bounce:host_dram:n0"
    assert engine.peak_allocated[pool] == 4096
    assert engine.allocated[pool] == 0
    assert all(event.done for event in done)
    assert [row["task"] for row in engine.trace if row["task"].endswith(":publish")] == [event.name for event in done]


@pytest.mark.parametrize("physical", (False, True))
def test_root_complex_contention_spans_stages(moe_case, physical):
    execution = _execution(moe_case, _policy(kvc_ddr_ratio=1), slow_rc=True)
    engine = execution.engine
    rc_row = "test:pcie_rc:h2d"
    if physical:
        die, = moe_case.machine.dies
        execution.stage_dies = {(0, 0): (die,), (0, 1): (replace(die, rank=1),)}
        rc_row = RootComplexKey(die.node, die.root_complex_id, "h2d").resource_name("test:")
        engine.extend((Resource(rc_row, 4, "bytes"),))
    ready = engine.submit("ready")
    copies = tuple(
        _submit_tier_transfer(execution, f"copy{stage}", 0, stage, None, 4, HOST_DRAM, "h2d", (ready,))
        for stage in range(2)
    )
    engine.advance()
    assert engine.serviced[rc_row] == 8
    assert max(event.time for event in copies) == pytest.approx(2)


def _attempt(name, start, finish, lo=0, hi=4, *, success=True, key=("kv", 7), amount=None):
    width = hi - lo if amount is None else amount
    return _IntervalAttempt(key, lo, hi, start, finish, OneHopDirectDma(
        payload_bytes=width, attempt_id=Slot.of(name), committed=success,
        failed_bytes=0 if success else width, endpoint_read_bytes=Slot.of(width),
        endpoint_write_bytes=Slot.of(width),
    ))


def test_route_reassembles_only_its_causal_terminal_completions():
    upstream = _RouteHop(SSD_NVME, HOST_DRAM, (_attempt("source", 0, 2),))
    retry = _attempt("retry", 2, 3, 0, 1, success=False)
    right = _attempt("right", 3, 4, 2, 4)
    left = _attempt("left", 2, 3, 0, 2)
    route = (upstream, _RouteHop(HOST_DRAM, HBM, (retry, left, right)))
    assert _validate_offload_route(("kv", 7), 4, HBM, route) == ("left", "right")
    with pytest.raises(ModelingError, match="destination"):
        _validate_offload_route(("kv", 7), 4, SSD_NVME, route)
    for invalid, message in (
        (replace(retry, start=0), "causal_byte_coverage"),
        (_attempt("wide", 2, 3, 0, 1, success=False, amount=4), "interval_or_key"),
        (replace(retry, delivery=("foreign", 7)), "interval_or_key"),
        (replace(retry, evidence=replace(retry.evidence, endpoint_read_bytes=Slot.of(0))), "endpoint_bytes"),
    ):
        with pytest.raises(ModelingError, match=message):
            _validate_offload_route(("kv", 7), 4, HBM, (upstream, replace(route[1], attempts=(invalid, left, right))))
    with pytest.raises(ModelingError, match="duplicate"):
        _validate_offload_route(("kv", 7), 4, HBM, (upstream, replace(route[1], attempts=(retry, retry, left, right))))
    for invalid_upstream in (_attempt("foreign", 0, 2, key=("foreign", 7)), _attempt("partial", 0, 2, 0, 1)):
        with pytest.raises(ModelingError, match="interval_or_key|do_not_tile"):
            _validate_offload_route(("kv", 7), 4, HBM, (replace(upstream, attempts=(invalid_upstream,)), route[1]))
    with pytest.raises(ModelingError, match="do_not_tile"):
        _validate_offload_route(("kv", 7), 4, HBM, (upstream, replace(route[1], attempts=(left,))))


def test_three_hop_coverage_crosses_upstream_chunk_boundaries():
    intermediate = StoragePoolId("cxl_mem")
    route = (
        _RouteHop(SSD_NVME, HOST_DRAM, (_attempt("a", 0, 1, 0, 1), _attempt("b", 0, 2, 1, 4))),
        _RouteHop(HOST_DRAM, intermediate, (_attempt("c", 2, 3),)),
        _RouteHop(intermediate, HBM, (_attempt("d", 3, 4),)),
    )
    assert _validate_offload_route(("kv", 7), 4, HBM, route) == ("d",)
    assert _validate_offload_route(("empty", 0), 0, HBM, ()) == ()


def test_pages_stay_in_one_tier_across_sliced_reads_and_writes():
    policy = _policy(kvc_ssd_ratio=0.5, kvc_ddr_ratio=0.25, kv_block_size=4)
    write = _access("write", "write", span=((0, 64),), payload=512)
    reads = tuple(_access(f"read{page}", "read", span=((page, page + 4),), payload=32)
                  for page in range(0, 64, 4))
    write_receipt, = project_state_tiers((write,), policy)
    receipts = project_state_tiers(reads, policy)
    for row in receipts:
        assert (row["ssd_bytes"], row["ddr_bytes"]) in {(32, 0), (0, 32), (0, 0)}
    for field in ("ssd_bytes", "ddr_bytes"):
        assert 0 < sum(row[field] for row in receipts) == write_receipt[field] < 512


def test_slotted_registry_gc_and_explicit_release(moe_case):
    @dataclass(frozen=True, slots=True)
    class SlottedWork:
        step: int

    execution = _execution(moe_case, _policy(kvc_ddr_ratio=1))
    slotted = SlottedWork(1)
    _access_registry(execution, slotted)["probe"] = ()
    del slotted
    gc.collect()
    assert not execution._offload_access_batches
    work = LogicalIterationWork(
        (), IterationPlan((RequestView("req", 1, 8, True, "decode"),)), 1, 1, 1, EMPTY_SLOT, "decode", "test",
    )
    _access_registry(execution, work)["probe"] = ()
    assert _access_registry(execution, work) == {"probe": ()}
    assert release_offload_access(execution, work) == 1
    assert not execution._offload_access_batches
    _access_registry(execution, work)["probe"] = ()
    del work
    gc.collect()
    assert not execution._offload_access_batches


def test_producer_groups_follow_event_sequence(moe_case):
    execution = _execution(moe_case, _policy(kvc_ddr_ratio=1))
    engine = execution.engine
    ready = engine.submit("ready")
    for index in range(7):
        engine.submit(f"pad{index}")
    first = engine.submit("zzz", after=(ready,), latency=3)
    second = engine.submit("aaa", after=(ready,), latency=1)
    assert (first.sequence, second.sequence) == (9, 10)
    done = schedule_kv_layer_writeback(
        execution, "step", 0, 0, 0, _work(), None,
        state_accesses=(_access("second", "write"), _access("first", "write")),
        access_events={"second": second, "first": first},
    )
    engine.advance()
    assert [event.name for event in done] == ["step:s0.l0:kv_writeback:0_ddr", "step:s0.l0:kv_writeback:1_ddr"]
    assert done[0].started == first.time and done[1].started == second.time


def test_expert_offload_bills_whole_misses(moe_case):
    execution = _execution(moe_case, _policy(expert_ddr_ratio=0.1))
    engine = execution.engine
    ready = engine.submit("ready")
    done = schedule_expert_layer_offload(execution, "expert", 0, 0, 0, 1, ready)
    engine.advance()
    assert done is not None and done.done
    assert engine.serviced["test:offload_ddr_h2d@r0:s0"] == 9_437_184


def _leaf(edges):
    occurrence = (0, 0, 0, "lag")
    lineage = CaptureAndCalibrationLineage(
        occurrence, ("lag",), "matrix", "test", "", "AIC",
        CaptureEligibility(True, "eager", "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    return LeafExecutionProgram(
        occurrence, "matrix", "test", "dag", ResourceWorkTerms(), lineage,
        StreamOverlapContract(0, "compute_main"),
        stages=(LeafStageSpec("read", latency_ms=2), LeafStageSpec("write", latency_ms=3)),
        sync_edges=edges,
    )


def test_seeded_leaf_window_and_restart_match_continuous_suffix():
    leaf = lower_leaf_program(_leaf((SyncEdge("write", "read", iteration_lag=1), SyncEdge("read", "write"))),
                              resolve_hardware_env("Ascend910_9382"))
    engine = Engine((), trace_limit=64)
    ready = engine.submit("ready")
    seed = engine.submit("seed", release=4)
    continuous = leaf.start(engine, "run", ready, iterations=2, iteration_seeds={(-1, "write"): seed})
    engine.advance()
    assert continuous.time == 14
    first_engine = Engine(())
    first = leaf.start_window(
        first_engine, "run", first_engine.submit("ready"), iterations=1,
        seeds={(-1, "write"): first_engine.submit("seed", release=4)},
    )
    first_engine.advance()
    assert first.carry_out[0, "write"].time == 9
    restarted = Engine((), trace_limit=64)
    restored = restarted.submit("restore", release=first.carry_out[0, "write"].time)
    tail = leaf.start_window(restarted, "run", restored, iterations=1,
                             start_iteration=1, seeds={(0, "write"): restored})
    restarted.advance()
    assert tail.complete.time == continuous.time
    assert [(row["task"], row["start_ms"], row["end_ms"]) for row in restarted.trace if ":iter1:" in row["task"]] == [
        (row["task"], row["start_ms"], row["end_ms"]) for row in engine.trace if ":iter1:" in row["task"]
    ]


def test_lag_missing_seed_and_zero_lag_cycles_are_rejected():
    engine = Engine(())
    ready = engine.submit("ready")
    direct = KernelProgram((Stage("read", previous=("write",)), Stage("write", after=("read",), latency=1)))
    with pytest.raises(ModelingError, match="iteration_seed_missing:write:-1"):
        direct.start(engine, "kernel", ready)
    lagged = lower_leaf_program(_leaf((SyncEdge("write", "read", iteration_lag=1),)),
                                resolve_hardware_env("Ascend910_9382"))
    with pytest.raises(ModelingError, match="iteration_seed_missing"):
        lagged.start(engine, "leaf", ready)
    cyclic = KernelProgram((Stage("self", after=("self",), latency=1),))
    with pytest.raises(ModelingError, match="zero_lag_cycle"):
        cyclic.start_window(engine, "kernel", ready, iterations=2, seeds={})
    with pytest.raises(ModelingError, match="zero_lag_cycle"):
        lower_leaf_program(_leaf((SyncEdge("read", "read"),)), resolve_hardware_env("Ascend910_9382"))
    with pytest.raises(ModelingError, match="zero_lag_cycle"):
        lower_leaf_program(_leaf((SyncEdge("read", "write"), SyncEdge("write", "read"))),
                           resolve_hardware_env("Ascend910_9382"))


def test_lag_two_preserves_old_seed_through_short_first_window():
    kernel = KernelProgram((Stage("state", latency=1, previous_lags=(("state", 2),)),))
    engine = Engine(())
    ready = engine.submit("ready")
    older = engine.submit("older", release=2)
    newer = engine.submit("newer", release=5)
    first = kernel.start_window(
        engine, "lag2", ready, iterations=1, seeds={(-2, "state"): older, (-1, "state"): newer},
    )
    assert first.carry_out[-1, "state"] is newer
    second = kernel.start_window(engine, "lag2", ready, iterations=1, start_iteration=1, seeds=first.carry_out)
    engine.advance()
    assert (first.complete.time, second.complete.time) == (3, 6)


def test_b4_offload_pure_logical_nodes_and_work(moe_case) -> None:
    """Offload accesses, expert, and KV modules run natively on LogicalOpNode / LogicalIterationWork."""
    from mindie_agent.sim.ir.bindings import DTypeCode, ResourceKey
    from mindie_agent.sim.ir.leaf_specs import CausalConvParams, RecurrentKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration
    from mindie_agent.sim.ir.op_domain_contracts import MemoryAccessDeclaration
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpFusionContract,
        OpLoweringContract,
        OpMemoryContract,
        OpMoeContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import (
        KernelExecutionDeclarations,
        MatrixExecutionDeclaration,
    )
    from mindie_agent.sim.prediction.frontend.iteration import LogicalIterationWork
    from mindie_agent.sim.prediction.offload.accesses import (
        _accesses_from_ops,
        _declared_memory_accesses,
    )
    from mindie_agent.sim.prediction.offload.expert import (
        _resolve_active_experts_from_op,
        is_routed_expert_entry_op,
    )
    from mindie_agent.sim.prediction.offload.kv import (
        _writer_occurrences,
        is_kv_or_state_entry_op,
        schedule_kv_iteration_offload,
    )

    routed_node = LogicalOpNode(
        "moe_gemm_0", "grouped_gemm", 0, "decode", (), (), (), (), "moe_ffn",
        execution=OpExecutionContract(
            moe=OpMoeContract(expected_active_experts=Slot.of(8.0)),
            matrix=Slot.of(MatrixExecutionDeclaration(quant_category=Slot.of(ResourceKey("routed_expert")))),
        ),
    )
    dense_node = LogicalOpNode("dense_0", "matmul", 0, "decode", (), (), (), (), "matmul")
    assert is_routed_expert_entry_op(routed_node)
    assert not is_routed_expert_entry_op(dense_node)
    assert _resolve_active_experts_from_op(routed_node) == 8.0

    execution = _execution(moe_case, _policy(expert_ddr_ratio=0.1))
    ready = execution.engine.submit("ready")
    done = schedule_expert_layer_offload(execution, "expert_ssa", 0, 0, 0, 1, ready, op=routed_node)
    execution.engine.advance()
    assert done is not None and done.done

    kv_node = LogicalOpNode(
        "kv_store_0", "cache_store", 0, "decode", (),
        (TensorSpec("kv_out", (1, 16, 128), DTypeCode.BF16, 4096),),
        (), (), "cache",
        execution=OpExecutionContract(
            memory=OpMemoryContract(memory_accesses=(MemoryAccessDeclaration("kv_cache", "write", 4096.0),)),
            lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(mte3_bytes=4096.0))),
        ),
        requests=("req-0",),
    )
    conv_node = LogicalOpNode(
        "conv_0", "recurrent", 0, "decode", (), (), (), (), "linear_attention",
        execution=OpExecutionContract(
            kernels=Slot.of(KernelExecutionDeclarations(
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_update",
                    causal_conv=Slot.of(CausalConvParams(channels=128, kernel_width=4)),
                )),
            )),
        ),
    )
    fused_conv_node = LogicalOpNode(
        "fused_conv_0", "vector", 0, "decode", (), (), (), (), "linear_attention",
        execution=OpExecutionContract(fusion=OpFusionContract(fusion_role=Slot.of("causal_conv1d"))),
    )
    draft_kv_node = replace(kv_node, op_id="draft_kv", capture=Slot.of(PhysicalCaptureDeclaration(producer_scope="draft")))

    assert is_kv_or_state_entry_op(kv_node)
    assert is_kv_or_state_entry_op(conv_node)
    assert is_kv_or_state_entry_op(fused_conv_node)
    assert not is_kv_or_state_entry_op(draft_kv_node)
    assert len(_writer_occurrences((kv_node, conv_node, draft_kv_node))) == 2

    plan = IterationPlan((RequestView("req-0", 1, 16, True, "decode"),), 0, "decode")
    logical_work = LogicalIterationWork((kv_node,), plan, 1, 1, 1, EMPTY_SLOT, "decode", "none")
    accesses = _accesses_from_ops(logical_work)
    assert accesses and accesses[0].bytes == 4096.0 and accesses[0].producer == "kv_store_0"
    assert _declared_memory_accesses(logical_work, kv_node) == accesses

    kv_exec = _execution(moe_case, _policy(kvc_ddr_ratio=1.0))
    kv_ready = kv_exec.engine.submit("kv_ready")
    events = schedule_kv_iteration_offload(
        kv_exec, "iter0", 0, _work(), kv_ready, (kv_node,), {"kv_store_0": kv_ready},
    )
    kv_exec.engine.advance()
    assert isinstance(events, tuple)


def test_b4_offload_ast_core_retired_legacy_fields() -> None:
    """Pure offload core helpers must not read legacy operator scalars or .recipe."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    banned_attrs_by_fn = {
        "mindie_agent/sim/prediction/offload/accesses.py": (
            {"_node_write_bytes", "_node_scope", "_declared_memory_accesses_logical"},
            {"recipe", "hbm_bytes", "capture_replay"},
        ),
        "mindie_agent/sim/prediction/offload/expert.py": (
            {"_is_routed_expert_entry_node", "_resolve_active_experts_from_op"},
            {"recipe", "local_shape"},
        ),
        "mindie_agent/sim/prediction/offload/kv.py": (
            {"_is_kv_or_state_entry_node", "_writer_occurrences"},
            {"recipe", "capture_replay", "local_shape"},
        ),
    }
    for rel_path, (fn_names, banned) in banned_attrs_by_fn.items():
        tree = ast.parse((root / rel_path).read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                found.add(node.name)
                attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
                assert not (attrs & banned), f"{rel_path}:{node.name} read banned attrs {attrs & banned}"
        assert found == fn_names
