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
from fractions import Fraction

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction.capacity import MemoryPolicy
from mindie_agent.sim.prediction.disaggregated.serving import (
    _iteration_endpoints_ns,
    _staging_copy_work,
    predict_pd,
)
from mindie_agent.sim.prediction.evaluation import context_for
from mindie_agent.sim.prediction.frontend.sparse_offload_builders import (
    OFFLOAD_COLD_FIRST_DECODE,
    OFFLOAD_INACTIVE_REQUEST,
    OFFLOAD_STEADY_LONG_DECODE,
    _classify_decode_requests,
)
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.offload.kv import _PreemptOffload, _schedule_memcache_import
from mindie_agent.sim.prediction.pd_connector import PDConnector, PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.prediction.runtime.ledger import Ledger
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_object, project_json
from mindie_agent.sim.schema.stack import PdKvTransferSpec
from mindie_agent.sim.schema.workload import RequestView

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


@pytest.mark.parametrize(("miss_rate", "steady_bytes"), ((0, 0), (0.07, 112), (Fraction(7, 100), 112)))
def test_sparse_tri_state_uses_exact_miss_rows(miss_rate: float | Fraction, steady_bytes: int) -> None:
    views = (
        RequestView("short", 1, 99, True, "decode"),
        RequestView("cold", 2, 200, True, "decode"),
        RequestView("steady", 2, 200, True, "decode"),
        RequestView("capped", 20, 200, True, "decode"),
    )
    result = _classify_decode_requests(
        views, topk_buffer_size=100, topk_width=100, block_size=1, kv_row_bytes=8, miss_rate=miss_rate,
        slot_ready_by_request={"cold": False, "steady": True, "capped": True}, slot_residency_by_request=None,
    )
    assert result["request_states"] == (
        OFFLOAD_INACTIVE_REQUEST, OFFLOAD_COLD_FIRST_DECODE,
        OFFLOAD_STEADY_LONG_DECODE, OFFLOAD_STEADY_LONG_DECODE,
    )
    assert {key: row["miss_h2d_bytes"] for key, row in result["per_request_offload"].items()} == {
        "short": 0, "cold": 800, "steady": steady_bytes, "capped": min(800, steady_bytes * 10),
    }
    assert result["per_request_offload"]["steady"]["miss_pairs"] == (14 if miss_rate else 0)


@pytest.fixture(scope="module")
def small_case() -> Case:
    return api.compose_case("qwen3-8b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 32, "output_tokens": 2, "concurrency": 1, "tp": 1, "num_devices": 1,
    })


def test_pd_serving_releases_source_through_the_ack_boundary(small_case: Case) -> None:
    report = plain_json_object(project_json(predict_pd(
        {**plain_json_object(small_case.to_dict()),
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
