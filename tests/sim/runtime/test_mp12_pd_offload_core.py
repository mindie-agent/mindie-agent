# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PD physical capacity, generation fences, and offload byte accounting."""

import os

import pytest
from _support.clean_step import build_clean_spec, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction.capacity import MemoryPolicy
from mindie_agent.sim.prediction.disaggregated.serving import (
    _iteration_endpoints_ns,
    _staging_copy_work,
    predict_pd,
)
from mindie_agent.sim.prediction.evaluation import context_for
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
    require_machine_memory_hierarchy,
)
from mindie_agent.sim.prediction.offload.kv import _PreemptOffload, _schedule_memcache_import
from mindie_agent.sim.prediction.pd_connector import PDConnector, PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.prediction.runtime.ledger import Ledger
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.stack_solvers import validate_sparse_kv_offload
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_object, project_json
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec

pytestmark = pytest.mark.tier0
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def test_staging_copy_sums_reads_and_writes_on_the_same_physical_port() -> None:
    port = "decode:die0:hbm"
    engine = Engine((Resource(port, 64, "bytes"),))
    work = _staging_copy_work({
        0: (
            {"name": "staging:a", "bytes": 32, "stage": 0, "rank": 0, "resource": port},
            {"name": "staging:b", "bytes": 64, "stage": 1, "rank": 0, "resource": port},
        ),
    })
    done = engine.submit("copy_to_final", work)
    engine.advance()
    assert work == {port: 192}
    assert engine.serviced[port] == 192
    assert done.time == 3


def test_pd_iteration_endpoints_are_ordered_integer_nanoseconds() -> None:
    engine = Engine(())
    submitted = engine.submit("submit", release=0.000002)
    device = engine.submit("device_complete", after=(submitted,), latency=0.000003)
    complete = engine.submit("complete", after=(device,), latency=0.000007)
    step = ScheduledIteration(
        0, 0, complete, 0.000001, "decode", 1, 1, EMPTY_SLOT, "none", 0, {},
        device, {}, {}, host_submits=((0, 0, submitted),),
    )
    engine.advance()
    assert _iteration_endpoints_ns(step) == {
        "start_ns": 1, "first_submit_ns": 2, "device_end_ns": 5, "end_ns": 12,
    }


def test_directed_cut_is_charged_after_startup() -> None:
    spec = PdKvTransferSpec("blocking", protocol="v2", transport_path="ubmem")
    connector = PDConnector({"bytes_per_s": 16_000, "hop_startup_us": 20_000}, transfer_spec=spec)
    engine = Engine(())
    ready = engine.submit("published")
    handoff = PDHandoff.build("cut", (PDTransfer(0, 1, 32), PDTransfer(0, 1, 64)))
    done = connector.submit_handoff(
        engine, handoff, source_ready_by_rank={0: ready}, destination_ready_by_rank={1: ready},
    )
    engine.advance()
    assert spec.release_policy == "ack"
    assert connector.handoff_start_ms("cut") == pytest.approx(20)
    assert connector.handoff_service_bound_ms("cut") == pytest.approx(6)
    assert done.time == pytest.approx(26)


@pytest.mark.parametrize("protocol_boundary", ("ack", "quiesced"))
def test_v1_timeout_never_releases_before_protocol_and_reader_fences(protocol_boundary: str) -> None:
    spec = PdKvTransferSpec(
        "blocking", protocol="v1", transport_path="roce", release_policy="delayed_free",
    )
    connector = PDConnector({"bytes_per_s": 32_000}, transfer_spec=spec)
    engine = Engine(())
    ready = engine.submit("source_ready")
    timeout = engine.submit("Delaying free timeout", release=3)
    reader = engine.submit("last_local_reader", release=8)
    safe = engine.future(protocol_boundary)
    first = PDHandoff.build("first", (PDTransfer(0, 1, 32, source_storage="slot0", source_version=4),))
    second = PDHandoff.build("second", (PDTransfer(0, 1, 32, source_storage="slot0", source_version=5),))
    released: dict[int, Event] = {}

    def submit(handoff: PDHandoff) -> Event:
        return connector.submit_handoff(
            engine, handoff, source_ready_by_rank={0: ready}, destination_ready_by_rank={1: ready},
            source_last_use_by_rank={0: reader}, source_policy_eligible_by_rank={0: timeout},
            source_ack_by_rank={0: safe} if protocol_boundary == "ack" else None,
            source_quiesced_by_rank={0: safe} if protocol_boundary == "quiesced" else None,
            source_releases_out=released,
        )

    with pytest.raises(ModelingError, match="requires_policy_and_protocol_fences"):
        connector.submit_handoff(
            engine, first, source_ready_by_rank={0: ready}, destination_ready_by_rank={1: ready},
            source_policy_eligible_by_rank={0: timeout},
        )
    submit(first)
    domain = Ledger.domains(engine)["pd:prefill"]
    epoch_before = domain.epoch
    engine.advance(until=(timeout,))
    assert not released[0].done and not safe.done
    engine.resolve(safe)
    with pytest.raises(ModelingError, match="pd_source_reuse_before_free"):
        submit(second)
    assert domain.epoch == epoch_before
    engine.advance(until=(released[0],))
    assert released[0].time == reader.time == 8
    assert not domain.grants
    epoch_at_free = domain.epoch
    submit(second)
    assert engine.now == 8 and domain.epoch > epoch_at_free > epoch_before
    assert {key.generation for key in domain.grants} == {5}
    engine.advance()
    assert not domain.grants


def test_sparse_kv_offload_p22_guards_and_attention_traffic(small_case: Case) -> None:
    glm = load_model("glm-5.3-flash")
    validate_sparse_kv_offload(glm, "A3", sparse_kv_offload=True, kv_cache_dtype="bf16")
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_a2_a3_only"):
        validate_sparse_kv_offload(glm, "A5", sparse_kv_offload=True, kv_cache_dtype="bf16")
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_uncompressed_index_topk"):
        validate_sparse_kv_offload(load_model("qwen3-8b"), "A3", sparse_kv_offload=True, kv_cache_dtype="bf16")
    pp2_parallel = resolve_scenario(build_clean_spec(
        "glm-5.3-flash", "Ascend910_9362", options={
            "admission_mode": _PROBE, "layers": 4, "pp": 2, "tp": 1, "num_devices": 2, "language_model_only": True,
        },
    )).parallel
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_pcp_dcp_pp_1"):
        validate_sparse_kv_offload(
            glm,
            "A3",
            sparse_kv_offload=True,
            kv_cache_dtype="bf16",
            parallel=pp2_parallel,
        )
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_buffer_below_topk"):
        validate_sparse_kv_offload(
            glm, "A3", sparse_kv_offload=True, kv_cache_dtype="bf16", topk_buffer_size=128,
        )
    hierarchy = require_machine_memory_hierarchy(small_case.machine)
    zero = plan_attention_traffic(
        AttentionAccessSpec((1,), (200,), row_bytes=8, topk=100, selected_rows_known=True),
        hierarchy,
        AttentionSchedule(),
    )
    active = plan_attention_traffic(
        AttentionAccessSpec((1,), (200,), row_bytes=8, topk=100, selected_rows_known=False),
        hierarchy,
        AttentionSchedule(),
    )
    assert zero.logical_read_bytes == zero.hbm_read_bytes == 0
    assert active.logical_read_bytes > 0 and active.hbm_read_bytes > 0


@pytest.fixture(scope="module")
def small_case() -> Case:
    return compose_clean_case("qwen3-8b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 32, "output_tokens": 2, "concurrency": 1, "tp": 1, "num_devices": 1,
    })


def test_pd_serving_releases_source_through_the_ack_boundary(small_case: Case) -> None:
    raw_case = {
        "machine": plain_json_object(small_case.machine.to_dict()),
        "model": plain_json_object(small_case.model.to_dict()),
        "workload": plain_json_object(small_case.workload.to_dict()),
        "runtime": {
            "parallel": plain_json_object(small_case.runtime.parallel.to_dict()),
            "max_num_seqs": small_case.runtime.max_num_seqs,
            "max_num_batched_tokens": small_case.runtime.max_num_batched_tokens,
            "max_model_len": small_case.runtime.max_model_len,
            "kv_block_size": small_case.runtime.kv_block_size,
            "graph_capture_mode": small_case.runtime.graph_capture_mode,
            "submission": plain_json_object(small_case.runtime.submission),
            "admission": plain_json_object(project_json(small_case.runtime.admission)),
        },
        "slo": plain_json_object(small_case.slo.to_dict()),
    }
    report = plain_json_object(project_json(predict_pd(
        {**raw_case,
         "pools": {"prefill": {"slo": {"ttft_ms": 100}}, "decode": {"slo": {"tpot_ms": 100}}},
         "connector": {"bytes_per_s": 12.5e9, "receive_storage": "staging"}},
        transfer_spec=PdKvTransferSpec("blocking", protocol="v2", transport_path="ubmem"),
        admission_mode=_PROBE, event_limit=4096,
    )))
    assert report["status"] == "modeled"
    assert report["execution"]["connector"]["transport_path"] == "ubmem"
    handoff, = report["execution"]["pd_handoffs"]
    assert handoff["consumer_ready_ms"] > handoff["transport_complete_ms"] >= handoff["transfer_start_ms"]
    ack, = (row for row in report["events"] if row["metadata"].get("boundary") == "pd_source_ack")
    assert handoff["source_release_ms"] >= ack["end_ms"] >= handoff["transport_complete_ms"]
    assert len(report["traces"]) == 2
    for trace in report["traces"]:
        stamps = [trace[key] for key in ("start_ns", "first_submit_ns", "device_end_ns", "end_ns")]
        assert all(type(stamp) is int for stamp in stamps)
        assert stamps == sorted(stamps)


@pytest.fixture
def offload_replay(small_case: Case) -> DeclaredGraphReplay:
    evaluation = context_for(small_case, None, None, None)
    return DeclaredGraphReplay(
        small_case, evaluation.cost, bindings=evaluation.bindings, evaluation=evaluation,
        engine=Engine((), trace_limit=128), memory_policy=MemoryPolicy(kvc_ddr_ratio=1),
    )


@pytest.mark.parametrize(("external", "local", "remaining"), ((20, 16, 4), (12, 16, 0), (16, 16, 0)))
def test_memcache_import_and_recompute_skip_share_the_missing_suffix(
    offload_replay: DeclaredGraphReplay, external: int, local: int, remaining: int,
) -> None:
    engine = offload_replay.engine
    lookup = engine.submit("lookup", release=1)
    grant = engine.submit("grant", release=2)

    def load(imported: int, skipped: int) -> Event:
        return _schedule_memcache_import(
            offload_replay, "memcache", 0, 0, None, external_hit=external, local_computed=local,
            imported_tokens=imported, skip_recompute_tokens=skipped, row_bytes=8,
            lookup_ready=lookup, destination_ready=grant,
        )

    with pytest.raises(ModelingError, match="memcache_import_and_skip_require_missing_suffix"):
        load(remaining + 1, remaining)
    with pytest.raises(ModelingError, match="memcache_import_and_skip_require_missing_suffix"):
        load(remaining, remaining + 1)
    imported = load(remaining, remaining)
    engine.advance()
    assert imported.time is not None and imported.time >= 2
    assert engine.serviced["offload_ddr_h2d@r0:s0"] == remaining * 8


def test_preemption_save_and_restore_use_one_batch_per_direction(offload_replay: DeclaredGraphReplay) -> None:
    engine = offload_replay.engine
    rank, = (die.rank for die in offload_replay.stage_dies[0, 0])
    copier = _PreemptOffload(offload_replay, 0, 0)
    local_reader = engine.submit("local_reader", release=2)
    destination = engine.submit("restore_grant", release=3)
    key = ("preemption", 5, 2)
    saved = copier.save(key, {rank: (32, 64)}, local_reader)
    assert copier.save(key, {rank: (32, 64)}, local_reader) is saved
    for wrong_key in (("another", 5, 2), ("preemption", 4, 2), ("preemption", 5, 1)):
        with pytest.raises(ModelingError, match="missing_paired_save"):
            copier.restore(wrong_key, destination)
    restored = copier.restore(key, destination)
    assert copier.restore(key, destination) is restored
    with pytest.raises(ModelingError, match="conflicting_restore"):
        copier.restore(key, local_reader)
    engine.advance()
    assert restored.time is not None and restored.time > 3
    assert saved.time is not None and saved.time > 2
    assert engine.serviced["offload_ddr_d2h@r0:s0"] == 96
    assert engine.serviced["offload_ddr_h2d@r0:s0"] == 96
    assert [row["metadata"]["abi"] for row in engine.trace if "abi" in row["metadata"]] == [
        "_C_ascend.swap_blocks_batch", "_C_ascend.swap_blocks_batch",
    ]


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_native_swap_blocks_batch_round_trip() -> None:
    import torch
    import torch_npu
    from vllm_ascend.utils import enable_custom_op

    assert torch_npu.npu.device_count() > 0
    torch_npu.npu.set_device("npu:0")
    assert enable_custom_op()
    expected = torch.arange(96, dtype=torch.uint8)
    original = expected.to("npu:0")
    saved = torch.empty_like(expected, pin_memory=True)
    restored = torch.zeros_like(original)
    sizes = torch.tensor((32, 64), dtype=torch.int64)

    def blocks(tensor: torch.Tensor) -> torch.Tensor:
        return torch.tensor((tensor.data_ptr(), tensor.data_ptr() + 32), dtype=torch.int64)

    torch.ops._C_ascend.swap_blocks_batch(blocks(original), blocks(saved), sizes, 1)
    torch_npu.npu.synchronize()
    assert torch.equal(saved, expected)
    torch.ops._C_ascend.swap_blocks_batch(blocks(saved), blocks(restored), sizes, 0)
    torch_npu.npu.synchronize()
    assert torch.equal(restored.cpu(), expected)


def test_b4_host_submission_zero_kernel_view_logical_nodes() -> None:
    """Host submission evaluates zero-kernel views natively on LogicalOpNode without false-rejecting contiguous views."""
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import OpPortContract
    from mindie_agent.sim.ir.op_domain_contracts import (
        LogicalOpAttributes,
        TensorLayoutDeclaration,
    )
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.runtime.host_submission import (
        StarsDescriptorQueue,
        StarsSpec,
        is_zero_kernel_view,
    )

    # Contiguous view/barrier with logical_attrs.view=True and NO source_layout (local_tp/sequence_parallel/ssa_builder).
    contiguous_view = LogicalOpNode(
        "view_0", "view", 0, "decode", (), (), (), (), "view",
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)),
    )
    zero_launch_barrier = LogicalOpNode(
        "bar_0", "barrier", 0, "decode", (), (), (), (), "barrier",
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)),
        execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
    )
    strided_unproven_slice = LogicalOpNode(
        "slice_0", "slice_view", 0, "decode", (), (), (), (), "view",
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)),
    )
    non_dense_slice = LogicalOpNode(
        "slice_1", "slice_view", 0, "decode", (), (), (), (), "view",
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)),
        ports=OpPortContract(
            source_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((4, 8)), strides=(16, 1))),
        ),
    )
    active_tensor_view = LogicalOpNode(
        "view_work", "tensor_view", 0, "decode", (), (), (), (), "view",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(aiv_ops=128.0))),
        ),
    )
    assert is_zero_kernel_view(contiguous_view)
    assert is_zero_kernel_view(zero_launch_barrier)
    assert not is_zero_kernel_view(strided_unproven_slice)
    assert not is_zero_kernel_view(non_dense_slice)
    assert not is_zero_kernel_view(active_tensor_view)

    engine = Engine((Resource("aic", 1.0, "ops"),))
    ready = engine.submit("ready")
    queue = StarsDescriptorQueue(StarsSpec("die", 64, 1, 0.5, 1.0, "descriptor_ready", "test"))
    done, rec = queue.submit_kernel(
        engine, replay=0, stream="compute", kernel_occurrence=0,
        descriptor_ready=ready, work={}, op=Slot.of(contiguous_view),
    )
    engine.advance()
    assert done.done and not rec.present


def test_b4_tile_solver_and_dp_cohort_dedup_pure_ssa() -> None:
    """Tile solver and DP cohort dedup consume LogicalOpNode / PhysicalKernelOp without shadow IR."""
    from mindie_agent.sim.ir.bindings import ResolvedAbiCapability
    from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.runtime.dp_cohort_dedup import (
        _dag_reachability_masks,
        _has_megamoe_cross_dp_group,
        _ops_symmetric,
    )
    from mindie_agent.sim.prediction.runtime.tile_solver import (
        TileCandidate,
        TileShape,
        _resolve_problem_geometry,
    )

    cand_logical = TileCandidate("resident_1pass", TileShape(64, 64, 64), 2, (1, 0), 1, 1, (), logical_flops=2 * 32 * 128 * 256)
    logical_mat = LogicalOpNode(
        "mat_0", "matmul", 0, "decode", (), (), (), (), "matmul",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(32, 128, 256))),
    )
    geo_logical = _resolve_problem_geometry(cand_logical, Slot.of(logical_mat))
    assert geo_logical.present and geo_logical.value[:3] == (32, 128, 256)

    abi = ResolvedAbiCapability("gmm", "gmm", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    cand_phys = TileCandidate("resident_1pass", TileShape(64, 64, 64), 2, (1, 0), 1, 1, (), logical_flops=2 * 64 * 128 * 256)
    phys_grouped = PhysicalKernelOp(
        (0, 0, 0, "gmm_0"), ("gmm_0",), "matrix", abi, (), (),
        MatrixKernelSpec(
            variant="grouped_gemm", m=64, n=128, k=256,
            grouped=Slot.of(GroupedMatrixParams(group_rows=(16, 16, 16, 16))),
        ),
        0, EMPTY_SLOT, 0, "eager", (), (),
    )
    geo_phys = _resolve_problem_geometry(cand_phys, Slot.of(phys_grouped))
    assert geo_phys.present and geo_phys.value[3] == (16, 16, 16, 16)

    n0 = LogicalOpNode(
        "op0", "matmul", 0, "decode", (), (), (), (), "matmul",
        sharding=OpShardingContract(group_ranks=(0, 1)), requests=("req-a",),
    )
    n1 = LogicalOpNode(
        "op0", "matmul", 0, "decode", (), (), (), (), "matmul",
        sharding=OpShardingContract(group_ranks=(2, 3)), requests=("req-b",),
    )
    n_diff = LogicalOpNode(
        "op0", "matmul", 0, "decode", (), (), (), (), "matmul", requests=("req-b",),
        logical_attrs=LogicalOpAttributes(top_k=Slot.of(4)),
    )
    assert _ops_symmetric(n0, n1, "r0", {"req-a": "q0"}, "r1", {"req-b": "q0"})
    assert not _ops_symmetric(n0, n_diff, "r0", {"req-a": "q0"}, "r1", {"req-b": "q0"})

    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract

    megamoe = LogicalOpNode(
        "mm_0", "moe_dispatch", 0, "decode", (), (), (), (), "moe_transport",
        sharding=OpShardingContract(wire_bytes=Slot.of(8192.0)),
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("megamoe"))),
    )
    assert _has_megamoe_cross_dp_group((megamoe,))

    c0 = LogicalOpNode("c0", "matmul", 0, "decode", (), (), (), (), "matmul")
    c1 = LogicalOpNode("c1", "barrier", 0, "decode", (), (), (), ("c0",), "barrier")
    anc, desc = _dag_reachability_masks((c0, c1))
    assert (anc[1] & 1) == 1 and (desc[0] & 2) == 2


def test_b4_runtime_and_serving_ast_locks() -> None:
    """Enforce L3 purity, zero hot-loop semantic_projection, and retired dead paths across B4 runtime/serving files."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    l4_forbidden = ("fusion_regions", "graph_rewrite", "frontend.iteration")
    for rel in (
        "mindie_agent/sim/prediction/runtime/dp_cohort_dedup.py",
        "mindie_agent/sim/prediction/runtime/host_submission.py",
        "mindie_agent/sim/prediction/runtime/tile_solver.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert "query_ports" not in text
        l4_hits = [
            node.module
            for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.ImportFrom) and node.module and any(bad in node.module for bad in l4_forbidden)
        ]
        assert not l4_hits, f"{rel} illegally imports L4 {l4_hits}"

    dedup_text = (root / "mindie_agent/sim/prediction/runtime/dp_cohort_dedup.py").read_text(encoding="utf-8")
    assert "expand_dedup_graph_artifacts" not in dedup_text
    dedup_tree = ast.parse(dedup_text)
    dedup_symbols = {
        n.attr if isinstance(n, ast.Attribute) else n.id
        for n in ast.walk(dedup_tree)
        if isinstance(n, (ast.Attribute, ast.Name))
    }
    assert "semantic_projection" not in dedup_symbols
    dedup_defs = {n.name for n in ast.walk(dedup_tree) if isinstance(n, ast.FunctionDef)}
    assert {"_mirror_replica_resources", "_ops_symmetric"} <= dedup_defs

    serving_text = (root / "mindie_agent/sim/prediction/disaggregated/serving.py").read_text(encoding="utf-8")
    assert "bindings.recipes" not in serving_text
    serving_runtime_modules = {
        stmt.module
        for stmt in ast.parse(serving_text).body
        if isinstance(stmt, ast.ImportFrom) and stmt.module
    }
    assert "mindie_agent.sim.schema.operators" not in serving_runtime_modules, (
        "schema.operators must be TYPE_CHECKING-only in serving.py"
    )

    core_checks = {
        "mindie_agent/sim/prediction/runtime/host_submission.py": ("is_zero_kernel_view", {"local_shape", "layout"}),
        "mindie_agent/sim/prediction/runtime/tile_solver.py": ("_resolve_logical_problem_geometry", {"local_shape", "flops"}),
        "mindie_agent/sim/prediction/runtime/dp_cohort_dedup.py": ("_has_megamoe_cross_dp_group", {"link_bytes"}),
    }
    for rel, (fn_name, banned) in core_checks.items():
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        assert not (attrs & banned), f"{rel}:{fn_name} read banned attrs {attrs & banned}"
