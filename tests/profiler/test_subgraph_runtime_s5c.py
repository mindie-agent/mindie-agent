# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C regression tests for P10 distributed non-participants and P14 absorbed_mla shapes.

[Role]
  Verify P10 (non-participating ranks in strided/non-zero-based collective
  subgraphs cleanly return skipped_non_participant instead of failing with
  non_positive_measured_duration, and world merge always selects participating
  ranks over non-participants) and P14 (n1_absorbed_mla actual_shape validation
  and propagation in multi-node subgraphs without masking real capture errors).

[Invariants]
  * Pure CPU (DEV-ZERO-CTX); zero torch_npu imports or live NPU allocations.
  * Every test writes only inside pytest tmp_path.

[Timeouts & Locks]
  Deterministic in-memory and bounded multi-thread sync (<3s total).

[Side-Effect Policy]
  Writes only under pytest tmp_path.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from tests.profiler.test_bench_campaign_spine import (
    _CampaignProtocol, _compile_case, _group_handles, _make_v2_case, _make_v2_plan,
)
from tests.profiler.test_bench_kvlen_contract import _make_full_npu_torch
from tests.profiler.test_bench_operators import FakeBackend

from mindie_agent.profiler.bench import (
    campaign_runner,
    campaign_store,
    env_fingerprint,
    subgraph_runtime,
)


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0
        self.reset_calls = 0

    def replay(self) -> None:
        self.replays += 1

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeGraphRuntime:
    def __init__(self, *, fail_capture_reason: str | None = None) -> None:
        self.fail_capture_reason = fail_capture_reason
        self._graph_captures = 0

    def synchronize(self) -> None:
        return None

    def capture(self, fn, case_id: str):
        if self.fail_capture_reason is not None:
            return None, {
                "status": "capture_failed",
                "case_id": case_id,
                "mode": "aclgraph",
                "reason": self.fail_capture_reason,
            }
        self._graph_captures += 1
        return (_FakeGraph(), fn()), {"status": "captured", "case_id": case_id, "mode": "aclgraph"}

    def replay(self, captured):
        graph, out = captured
        graph.replay()
        return out


class _MultiRankBroker:
    """Thread barrier for deterministic world_size=4 all_gather_object tests."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._epochs: dict[Any, int] = {}
        self._vals: dict[Any, dict[int, Any]] = {}
        self._last: dict[Any, list[Any]] = {}

    def all_gather_object(self, out: list[Any], obj: Any, group: Any = None) -> None:
        rk = int(threading.current_thread().name.split("-")[1])
        key = group if group is not None else "WORLD"
        expected = len(group) if isinstance(group, tuple) else self.world_size
        with self._cond:
            epoch = self._epochs.get(key, 0)
            bucket = self._vals.setdefault(key, {})
            bucket[rk] = obj
            if len(bucket) == expected:
                snap = [bucket[r] for r in sorted(bucket)]
                bucket.clear()
                self._epochs[key] = epoch + 1
                self._last[key] = snap
                self._cond.notify_all()
            else:
                while self._epochs.get(key, 0) == epoch:
                    self._cond.wait(timeout=5.0)
                snap = self._last[key]
        out[:] = list(snap)


def test_p10_non_participating_rank_returns_skipped_never_non_positive_duration() -> None:
    """P10: Non-participant rank in strided [0, 4] or non-zero [4, 12] never fails with 0.0ms error."""
    backend = FakeBackend()
    case_04 = _make_v2_case(
        acq="acq-p10-04",
        builder="all_to_all_v",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[0, 4],
        link_tiers=["intra_node"],
        upstream_abi="HcclAlltoAll",
        abi_backend="hccl_mc2",
    )
    case_412 = _make_v2_case(
        acq="acq-p10-412",
        builder="all_gather",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[4, 12],
        link_tiers=["intra_node"],
        upstream_abi="HcclAllGather",
        abi_backend="hccl_mc2",
    )

    # 1. Direct execute_joint_case on rank 1 for [0, 4] -> skipped_non_participant, qualified=True.
    ctx_r1 = backend.context(rank=1, world_size=8)
    ex_r1 = subgraph_runtime.OperatorExecutor(backend.torch, ctx_r1)
    rt_r1 = SimpleNamespace(rank=1, world_size=8, synchronize=lambda: None, groups={})
    rec = subgraph_runtime.execute_joint_case(ex_r1, case_04, _CampaignProtocol(), rt_r1)
    assert rec["status"] == "skipped_non_participant"
    assert rec["non_participant"] is True
    assert rec["participating_ranks"] == [0, 4]
    assert rec["qualified"] is True
    assert rec["minimum_ms"] == 0.0

    # 2. _execute_measured_case on rank 1 for [0, 4] -> skipped_non_participant, NOT failed!
    entry_r1, rows_r1, dest_r1 = campaign_runner._execute_measured_case(
        case_04,
        execution_plan=_compile_case(case_04, 8),
        executor=ex_r1,
        protocol=_CampaignProtocol(),
        runtime=rt_r1,
        stage="s1_joint",
        soc_arch="A3",
        rank=1,
        world_size=8,
        campaign_id="camp-p10",
        run_id="run-p10",
        env_id="env-p10",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest_r1 == "skipped"
    assert rows_r1 == []
    assert entry_r1["status"] == "skipped_non_participant"
    assert entry_r1["qualified"] is True
    assert entry_r1["reason"] is None
    assert entry_r1["participating_ranks"] == [0, 4]

    # 3. _execute_measured_case on rank 0 for [4, 12] -> skipped_non_participant, NOT failed!
    ctx_r0 = backend.context(rank=0, world_size=16)
    ex_r0 = subgraph_runtime.OperatorExecutor(backend.torch, ctx_r0)
    rt_r0 = SimpleNamespace(rank=0, world_size=16, synchronize=lambda: None, groups={})
    entry_r0, rows_r0, dest_r0 = campaign_runner._execute_measured_case(
        case_412,
        execution_plan=_compile_case(case_412, 16),
        executor=ex_r0,
        protocol=_CampaignProtocol(),
        runtime=rt_r0,
        stage="s1_joint",
        soc_arch="A3",
        rank=0,
        world_size=16,
        campaign_id="camp-p10",
        run_id="run-p10",
        env_id="env-p10",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest_r0 == "skipped"
    assert rows_r0 == []
    assert entry_r0["status"] == "skipped_non_participant"
    assert entry_r0["reason"] is None


def test_p10_multirank_campaign_strided_and_nonzero_subgroups_commit_cleanly(tmp_path) -> None:
    """P10: 4-rank campaign with [0, 2] and [2, 3] (rank 0 non-participant!) commits both ok."""
    c_02 = _make_v2_case(
        acq="acq-02",
        builder="all_reduce",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[0, 2],
        link_tiers=["intra_node"],
        upstream_abi="hcclAllReduce",
        abi_backend="hccl_mc2",
    )
    c_23 = _make_v2_case(
        acq="acq-23",
        builder="all_reduce",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[2, 3],
        link_tiers=["intra_node"],
        upstream_abi="hcclAllReduce",
        abi_backend="hccl_mc2",
    )
    plan = campaign_store.seal_payload(
        {**_make_v2_plan([c_02, c_23], plan_id="p10-w4"), "stage": "s1_joint", "world_size": 4},
        "plan_sha256",
    )
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend910_9362",
        soc_arch="A3",
        observed_clock_mhz=1650.0,
        clock_source="test",
        environ={},
    )
    broker = _MultiRankBroker(world_size=4)
    results: dict[int, dict[str, Any]] = {}
    errors: list[BaseException] = []
    camp_dir = tmp_path / "p10-camp"

    compiled = [_compile_case(case, 4) for case in (c_02, c_23)]

    def _worker(rk: int) -> None:
        try:
            be = FakeBackend()
            fd = SimpleNamespace(
                is_initialized=lambda: True,
                get_world_size=lambda g=None: len(g) if isinstance(g, tuple) else 4,
                all_reduce=lambda tensor, op=None, group=None: tensor,
                all_gather_object=broker.all_gather_object,
                ReduceOp=SimpleNamespace(MAX="MAX"),
            )
            groups = _group_handles(compiled, rk)
            rt = SimpleNamespace(
                dist=fd,
                initialized=True,
                rank=rk,
                world_size=4,
                groups=groups,
                synchronize=lambda: None,
            )
            ctx = be.context(
                dist=fd,
                dist_initialized=True,
                groups=groups,
                rank=rk,
                world_size=4,
            )
            results[rk] = campaign_runner.run_campaign(
                plan,
                campaign_dir=camp_dir,
                env_fingerprint=env_fp,
                executor=subgraph_runtime.OperatorExecutor(be.torch, ctx),
                protocol=_CampaignProtocol(repeat_us=20.0 + rk),
                runtime=rt,
                stage="s1_joint",
                rank=rk,
                world_size=4,
                l2_bytes=1024,
                nominal_clock_mhz=1650.0,
                run_id="run-p10-w4",
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,), name=f"rank-{r}") for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, errors
    manifest = results[0]
    assert manifest["blocked_cases"] == []
    assert len(manifest["cases"]) == 2
    by_acq = {c["acquisition_uid"]: c for c in manifest["cases"]}
    assert by_acq["acq-02"]["status"] == "ok"
    assert by_acq["acq-02"]["participating_ranks"] == [0, 2]
    assert by_acq["acq-02"]["rank"] == 0
    assert by_acq["acq-23"]["status"] == "ok"
    assert by_acq["acq-23"]["participating_ranks"] == [2, 3]
    assert by_acq["acq-23"]["rank"] == 2  # Participating rank 2 won over non-participant rank 0!

    # Node-level non-SPMD subset [2, 3] vs SPMD [0, 1] detection.
    node_non_spmd = {"nodes": [{"node_id": "c0", "kind": "collective", "op": "all_reduce", "group_ranks": [2, 3]}]}
    assert subgraph_runtime._case_participating_ranks(node_non_spmd, world_size=4) == (2, 3)
    node_spmd = {"nodes": [{"node_id": "c0", "kind": "collective", "op": "all_reduce", "group_ranks": [0, 1]}]}
    assert subgraph_runtime._case_participating_ranks(node_spmd, world_size=4) == ()


def test_p14_n1_absorbed_mla_subgraph_actual_shape_and_propagation() -> None:
    """P14: n1_absorbed_mla with logical kv_heads=8/32, head_dim=128/512/576, and ragged q_len qualifies."""
    torch, _calls = _make_full_npu_torch()
    ctx = {
        "torch": torch,
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "budget": {"cap_bytes": 52 * 1024 ** 3},
        "_actual_shape": {},
    }
    executor = subgraph_runtime.OperatorExecutor(torch, ctx)

    # Exact k2-0377d85f091aa354 motif: n0_add_rms_norm -> n1_absorbed_mla (kv_heads=8) -> n2_matmul
    case = {
        "case_id": "k2-0377d85f091aa354",
        "phase": "decode",
        "execution_modes": ["aclgraph"],
        "work_flops": 11_416_895_488,  # Subgraph total; must NOT pollute n1 _case_meta!
        "work_bytes": 425_196_544,
        "nodes": [
            {
                "node_id": "n0_add_rms_norm",
                "kind": "operator",
                "builder": "add_rms_norm",
                "dtype": "bf16",
                "shape": {"tokens": 256, "width": 4096},
            },
            {
                "node_id": "n1_absorbed_mla",
                "kind": "operator",
                "builder": "absorbed_mla",
                "dtype": "bf16",
                "layout": "TND",
                "shape": {
                    "head_dim": 512,
                    "heads": 1,
                    "is_prefill": 0,
                    "kv_heads": 8,
                    "kv_len": 8,
                    "q_len": 1,
                    "sequences": 256,
                    "tokens": 256,
                },
            },
            {
                "node_id": "n2_matmul",
                "kind": "operator",
                "builder": "matmul",
                "dtype": "bf16",
                "shape": {"m": 256, "k": 512, "n": 128},
            },
        ],
        "edges": [
            {"from": "n0_add_rms_norm", "to": "n1_absorbed_mla", "kind": "stream"},
            {"from": "n1_absorbed_mla", "to": "n2_matmul", "kind": "stream"},
        ],
        "timed_boundary": {"include": ["n0_add_rms_norm", "n1_absorbed_mla", "n2_matmul"]},
    }
    # Stub torch.allclose and clone on _NarrowStubTensor for FakeGraphRuntime output agreement.
    torch.allclose = lambda a, b, rtol=0.01, atol=0.01: True
    record = subgraph_runtime.execute_local_case(
        executor,
        case,
        _CampaignProtocol(repeat_us=120.0),
        runtime=_FakeGraphRuntime(),
        execution_modes=["aclgraph"],
    )
    # Multi-node subgraph work_flops/work_bytes must NOT leak into per-node _case_meta.
    assert ctx["_case_meta"]["work_flops"] is None
    assert ctx["_case_meta"]["work_bytes"] is None
    assert record["status"] == "ok"
    assert record["qualified"] is True
    assert record.get("shape_qualified", True) is True
    assert "n1_absorbed_mla" in record["node_shapes"]
    assert record["node_shapes"]["n1_absorbed_mla"]["kv_heads"] == 1
    assert record["node_shapes"]["n1_absorbed_mla"]["kv_len"] == 8

    # Also verify _node_shape_problem directly across all absorbed_mla invariants + strict rejections.
    mla_node_hd128 = {
        "node_id": "n1_absorbed_mla",
        "builder": "absorbed_mla",
        "shape": {
            "tokens": 784,
            "sequences": 112,
            "q_len": 8,
            "heads": 64,
            "kv_heads": 32,
            "head_dim": 128,
            "kv_len": 135,
        },
    }
    actual_valid = {
        "tokens": 784,
        "sequences": 112,
        "q_len": 8,  # The ragged query distribution preserves the requested maximum.
        "heads": 64,
        "kv_heads": 1,
        "head_dim": 512,
        "latent": 512,
        "rope": 64,
        "kv_len": 135,
        "single_backing": True,
    }
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, actual_valid) is None
    # Genuine divergences MUST still fail strictly!
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "heads": 32}) == "mismatch"
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "tokens": 512}) == "mismatch"
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "q_len": 7}) == "mismatch"
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "kv_len": 64}) == "mismatch"
    assert subgraph_runtime._node_shape_problem(
        {**mla_node_hd128, "shape": {**mla_node_hd128["shape"], "head_dim": 999}}, actual_valid
    ) == "mismatch"


def test_p14_capture_failure_reason_not_masked_by_secondary_shape_reason() -> None:
    """When aclgraph capture fails (p50_us=0), real capture_failed reason must not be masked."""
    torch, _calls = _make_full_npu_torch()
    bad_case = _make_v2_case(
        acq="acq-capfail",
        builder="rms_norm",
        shape={"tokens": 16, "width": 64},
        capture_mode="aclgraph",
    )
    ctx = {
        "torch": torch,
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "budget": {"cap_bytes": 52 * 1024 ** 3},
        "_actual_shape": {},
    }
    ex = subgraph_runtime.OperatorExecutor(torch, ctx)
    class CaptureWithMismatchedShape(_FakeGraphRuntime):
        def capture(self, fn, case_id):
            ctx["_actual_shape"] = {"node_shapes": {"n0": {"tokens": 16, "width": 32}}}
            return super().capture(fn, case_id)

    rt = CaptureWithMismatchedShape(fail_capture_reason="AclmdlRICaptureEnd_107025_real_error")

    entry, _rows, dest = campaign_runner._execute_measured_case(
        bad_case,
        execution_plan=_compile_case(bad_case, 1, stage="s0_local"),
        executor=ex,
        protocol=_CampaignProtocol(),
        runtime=rt,
        stage="s0_local",
        soc_arch="A3",
        rank=0,
        world_size=1,
        campaign_id="camp-cap",
        run_id="run-cap",
        env_id="env-cap",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest == "blocked"
    assert entry["status"] == "failed"
    assert "AclmdlRICaptureEnd_107025_real_error" in str(entry["reason"])
