# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Counterexamples executed through the production run-plan parser and campaign."""

from __future__ import annotations

import json
import os
import sys
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import local
from types import SimpleNamespace

import pytest
from mindie_agent.contracts.wire import read_bench_plan, write_bench_plan
from mindie_agent.profiler.bench import abi, timing
from mindie_agent.profiler.bench import campaign_runner as runner
from mindie_agent.profiler.bench import campaign_store as store
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_campaign_spine import _CampaignProtocol, _make_v2_case, _make_v2_plan
from tests.profiler.test_bench_operators import FakeBackend, FakeDtype
from tests.profiler.test_bench_timing_protocol import FakeTorch
from tests.profiler.test_s5c_r2_w4_ops_mhc_moe import _bare_torch, _GridKernel


class _Store(dict):
    def set(self, key, value):
        self[key] = value.encode()

    def check(self, keys):
        return all(key in self for key in keys)

    def compare_set(self, key, expected, value):
        assert expected == ""
        return self.setdefault(key, value.encode())


@pytest.fixture
def cli(monkeypatch, tmp_path):
    worker = local()
    monkeypatch.setattr(runner, "scoped_lease_env", lambda _: nullcontext())
    monkeypatch.setattr(timing, "close_context", lambda _: None)
    monkeypatch.setattr(abi, "device_properties", lambda *_a, **_k: {"name": "Ascend950DT_9582", "clock_mhz": 1800.0})
    monkeypatch.setattr(runner, "resolve_l2_bytes", lambda *_a, **_k: None)
    monkeypatch.setattr(runner, "_RDZV_TIMEOUT_S", 2.0)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")

    def run(plan, *, world=1, backend=None, options=None, protocol=None, env_version="test", suffix=""):
        torch = backend or FakeBackend().torch
        rendezvous = _Store()
        log = []
        world_group = tuple(range(world))

        class RankEnvironment:
            @property
            def environ(self):
                return ChainMap({"RANK": str(worker.rank), "WORLD_SIZE": str(world)}, os.environ)

            replace = staticmethod(os.replace)
            getpid = staticmethod(os.getpid)

        def all_reduce(tensor, *, group, op=None):
            log.append((worker.rank, "reduce", group, tensor.numel()))
            return tensor

        def new_group(ranks, *, timeout, use_local_synchronization):
            assert timeout.total_seconds() == 2.0
            assert use_local_synchronization is False
            group = tuple(ranks)
            log.append((worker.rank, "create", group, 0))
            return group

        dist = SimpleNamespace(
            PrefixStore=lambda _name, value: value,
            rendezvous=lambda *_a, **_kw: iter([(rendezvous, worker.rank, world)]),
            init_process_group=lambda *_a, **_kw: None,
            destroy_process_group=lambda *_a: None,
            get_process_group_ranks=lambda group: group,
            group=SimpleNamespace(WORLD=world_group), new_group=new_group,
            all_gather_object=lambda *_a, **_kw: pytest.fail("HCCL object consensus"),
            get_world_size=len, get_rank=lambda group: group.index(worker.rank),
            all_reduce=all_reduce, ReduceOp=SimpleNamespace(MAX="max"),
            reduce_scatter_tensor=lambda out, inp, *, group: log.append(
                (worker.rank, "rs", group, (out.numel(), inp.numel()))),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "torch_npu", torch.npu)
        monkeypatch.setitem(sys.modules, "torch.distributed", dist)
        monkeypatch.setattr(runner, "os", RankEnvironment())
        monkeypatch.setattr(runner, "probe_env_fingerprint", lambda **_kw: {
            "sku": "Ascend950DT_9582", "soc_arch": "A5", "cann_version": env_version,
            "observed_clock_mhz": 1800.0, "clock_source": "npu-smi_cur_freq_mhz",
            "timing_protocol_id": "l4-s5c-test", "cache_partition": "shared",
        })
        monkeypatch.setattr(timing, "admit_context", lambda **_kw: {
            "torch": torch, "torch_npu": torch.npu, "device": {"ordinal": 0},
            "protocol": protocol or _CampaignProtocol(repeat_us=20.0 + worker.rank),
            **(options or {}),
        })
        plan_path, out_path = tmp_path / "input.json", tmp_path / "output.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        campaign = tmp_path / f"campaign{suffix}"
        args = ["--plan", str(plan_path), "--campaign-dir", str(campaign), "--allow-cpu-smoke",
                "--output", str(out_path), "--stage", "auto"]

        def invoke(rank):
            worker.rank = rank
            return runner.main(args)

        if world == 1:
            assert invoke(0) == 0
        else:
            with ThreadPoolExecutor(max_workers=world) as threads:
                assert list(threads.map(invoke, range(world))) == [0] * world
        return json.loads(out_path.read_text()), log

    return run


def _case(builder, shape, *, acq="op", dtype="bf16", kind="operator", abi_name="", **fields):
    case = _make_v2_case(acq=acq, builder=builder, shape=shape, dtype=dtype, kind=kind,
                         upstream_abi=abi_name, residency="warm_l2")
    case.update(fields)
    return case


def _plan(*cases, **fields):
    plan = _make_v2_plan(list(cases))
    plan.update(fields)
    return store.seal_payload(plan, "plan_sha256")


def _collective(node_id, ranks=None, group=None, *, size=2):
    return {"node_id": node_id, "kind": "collective", "builder": "all_reduce", "op": "all_reduce",
            "dtype": "bf16", "shape": {"bytes": 4096, "group_size": size},
            **({"group_ranks": ranks} if ranks is not None else {}),
            **({"group": group} if group else {})}


def _graph(pre, timed):
    return _case(timed["builder"], timed["shape"], boundary="composite", phase="prefill",
                 nodes=[pre, timed], timed_boundary={"include": [timed["node_id"]]},
                 edges=[[pre["node_id"], timed["node_id"], "stream"]])


def _comm_case(ranks=None, group=None, **extra):
    node = _collective("n0", ranks, group)
    return _case("all_reduce", node["shape"], kind="collective", nodes=[node], **extra)


def test_S5C01(cli):
    vector = {"node_id": "add", "builder": "vector_add", "dtype": "bf16",
              "shape": {"tokens": 4, "width": 32}}
    case = _graph(_collective("ep", [2, 3], "ep"), vector)
    manifest, log = cli(_plan(case, stage="s1_joint"), world=4)
    assert {rank for rank, event, _, _ in log if event == "create"} == set(range(4))
    assert all(group == (2, 3) for _, _, group, _ in log)
    assert manifest["cases"][0]["participating_ranks"] == [2, 3]


def test_S5C02(cli, monkeypatch):
    case = _graph(_collective("world", group="world", size=4), _collective("tp", [0, 1], "tp"))
    plan = _plan(case, stage="s1_joint", budget_s=100.0)
    first, _ = cli(plan, world=4)
    assert [entry["participating_ranks"] for entry in first["cases"]] == [[0, 1], [2, 3]]
    read = store.CampaignStore.lookup

    def miss(self, *args, **kwargs):
        return None if kwargs["participating_ranks"] == (2, 3) else read(self, *args, **kwargs)

    monkeypatch.setattr(store.CampaignStore, "lookup", miss)
    second, log = cli(plan, world=4)
    assert second["cache_hit_count"] == 0
    assert {rank for rank, event, group, _ in log if event == "reduce" and group == tuple(range(4))} == set(range(4))
    expired, log = cli(_plan(case, stage="s1_joint", budget_s=1e-15), world=4)
    assert expired["blocked_cases"][0]["status"] == "deadline_exceeded"
    assert not any(event == "reduce" for _, event, _, _ in log)


def test_S5C03(cli):
    graph = _graph(_collective("tp", [0, 1], "tp"), _collective("world", group="world", size=4))
    plan = {"schema": runner.PLAN_V1_SCHEMA, "sku": "Ascend950DT_9582", "stage": "s1_joint", "cases": [graph]}
    manifest, log = cli(plan, world=4)
    assert manifest["cases"][0]["participating_ranks"] == [0, 1, 2, 3]
    assert {group for _, event, group, _ in log if event == "create"} == {(0, 1), (2, 3)}


def test_S5C04(cli):
    manifest, _ = cli(_plan(_comm_case(parallel={"tp": 2})), world=4)
    assert [(row["participating_ranks"], row["group_size"]) for row in manifest["cases"]] == [([0, 1], 2), ([2, 3], 2)]
    assert [row["p50_us"] for row in manifest["cases"]] == [22.0, 24.0]


def test_S5C05(cli):
    case = _comm_case()
    case["canonical_key"]["ordered_rank_placement"] = [2, 3]
    wire = write_bench_plan(read_bench_plan(json.dumps(_plan(_reseal(case))).encode()))
    manifest, log = cli(json.loads(wire), world=4)
    assert [row["participating_ranks"] for row in manifest["cases"]] == [[2, 3]]
    assert {group for _, _, group, _ in log} == {(2, 3)}


def test_S5C06(cli):
    first = _plan(_comm_case([2, 3], "ep"))
    cli(first, world=4)
    hit, _ = cli(first, world=4)
    assert hit["cache_hit_count"] == 1
    for plan, env in ((_plan(_comm_case([1, 3], "ep")), "test"), (first, "other")):
        miss, _ = cli(plan, world=4, env_version=env)
        assert miss["cache_hit_count"] == 0


def test_S5C07(cli):
    calls = []

    def causal_conv1d_fn(x, weight, **kwargs):
        calls.append((x.shape, weight.shape))
        return x

    causal_conv1d_fn.__module__ = "vllm_ascend.ops.causal_conv1d"
    case = _case("causal_conv1d_fn", {"tokens": 64, "width": 1024}, abi_name="aclnnCausalConv1d",
                 boundary="composite", phase="prefill", nodes=[])
    manifest, _ = cli(_plan(case), backend=_bare_torch(), options={"extra_modules": {
        "fla_npu.ops.ascendc": None,
        "vllm_ascend.ops.causal_conv1d": SimpleNamespace(causal_conv1d_fn=causal_conv1d_fn),
    }})
    assert calls == [((1024, 64), (1024, 4))]
    assert manifest["cases"][0]["boundary"] == "composite"


def _sort_options(log):
    return {"extra_modules": {"vllm_ascend.ops.triton.sharded_indexer": SimpleNamespace(
        _prepare_local_sort_inputs=_GridKernel("_prepare_local_sort_inputs", log),
        _pack_sorted_candidates=_GridKernel("_pack_sorted_candidates", log),
        _local_sort_inputs=lambda *_a: pytest.fail("allocating wrapper"),
    )}}


def test_S5C08(cli):
    launch = []
    case = _case("vector_pack_indices", {"rows": 16, "topk": 2048}, abi_name="_prepare_local_sort_inputs")
    cli(_plan(case), backend=_bare_torch(), options=_sort_options(launch))
    assert [entry[0] for entry in launch] == ["_prepare_local_sort_inputs"]
    assert launch[0][2][2].shape == launch[0][2][3].shape == (16, 1, 2048)


def test_S5C09(cli):
    launch = []
    cases = [_case("vector_pack_indices", {"rows": 16, "topk": 2048, "world_size": 2},
                   abi_name="_pack_sorted_candidates", acq=dtype, dtype=dtype) for dtype in ("fp16", "bf16")]
    manifest, _ = cli(_plan(*cases), backend=_bare_torch(), options=_sort_options(launch))
    assert [entry[0] for entry in launch] == ["_pack_sorted_candidates"]
    assert "score_dtype_unsupported:fp16" in manifest["blocked_cases"][0]["unmodeled_hint"]["reason"]


def test_S5C10(cli):
    backend = FakeBackend()
    args = []
    backend.torch.npu.npu_mla_prolog_v3 = lambda **kw: args.append(kw["token_x"].shape) or kw["token_x"]
    backend.torch.ops._C_ascend.npu_indexer_quant_cache = None
    cases = [
        _case("indexer_quant_cache", {"tokens": 256, "width": 132}, dtype="fp8_e4m3"),
        _case("mla_prolog_v3", {"tokens": 8, "heads": 16, "q_lora_rank": 1536, "width": 7680, "block_size": 128}),
    ]
    options = {"extra_modules": {"cann_ops_transformer": SimpleNamespace(
        indexer_quant_cache=lambda *_a, **_kw: pytest.fail("width 132 was dispatched"))}}
    manifest, _ = cli(_plan(*cases), backend=backend.torch, options=options)
    assert "width_unsupported:132" in manifest["blocked_cases"][0]["unmodeled_hint"]["reason"]
    assert args == [(8, 7680)]
    assert manifest["cases"][0]["actual_executed_shape"]["width"] == 7680


def _quant_case(scale, act=False):
    case = _case("quant_matmul", {"m": 16, "n": 256, "k": 256}, dtype="int8")
    dtypes = {"input": "int8", "weight": "int8", "output": "bf16", "weight_scale": scale}
    if act:
        dtypes["act_scale"] = "fp32"
    case["canonical_key"]["dtypes"] = dtypes
    return _reseal(case)


def _reseal(case):
    digest = store.canonical_key_digest(case["canonical_key"])
    case.update(canonical_key_digest=digest, case_id=f"k2-{digest}")
    return case


def test_S5C11(cli):
    case = _quant_case("bf16", act=True)
    case["nodes"][0]["dtypes"] = {"weight_scale": "fp32"}
    with pytest.raises(ProfilerUsageError, match="bench_effective_key_mismatch"):
        cli(_plan(case))
    case["canonical_key"]["dtypes"]["weight_scale"] = "fp32"
    backend = FakeBackend()
    cli(_plan(_reseal(case)), backend=backend.torch)
    assert [args[2].dtype.name for name, args, _ in backend.calls if name == "npu_quant_matmul"] == ["float32"]


def test_S5C12(cli):
    case = _quant_case("uint64")
    unsupported, _ = cli(_plan(case))
    assert "weight_scale_dtype_unsupported: uint64" in unsupported["blocked_cases"][0]["reason"]
    backend = FakeBackend()
    backend.torch.uint64 = FakeDtype("uint64", 8)
    cli(_plan(case), backend=backend.torch)
    assert [args[2].dtype.name for name, args, _ in backend.calls if name == "npu_quant_matmul"] == ["uint64"]


def test_S5C13(cli):
    calls = []
    case = _case("key_pool", {"tokens": 7, "sequences": 2, "q_len": 4, "width": 4096, "context_len": 0}, phase="prefill")
    manifest, _ = cli(_plan(case), backend=_bare_torch(), options={"extra_modules": {
        "cann_ops_transformer": SimpleNamespace(key_pool=lambda *args, **kw: calls.append((args, kw)) or args[0])
    }})
    args, kw = calls[0]
    assert args[6].values == [0, 0]
    assert kw["cu_seqlens"].values == [0, 4, 7]
    realized = manifest["cases"][0]["actual_executed_shape"]
    assert realized["kv_lens"] == [4, 3] and realized["pooled_rows"] == 1


def test_S5C14(cli):
    case = _comm_case([0, 1], link_payload_bytes=4096, hbm_bytes=8192, work_bytes=12288)
    manifest, _ = cli(_plan(case), world=2)
    entry = manifest["cases"][0]
    assert entry["qualified"]
    assert (entry["link_payload_bytes"], entry["hbm_bytes"], entry["work_bytes"]) == (4096, 8192, 12288)


def test_S5C15(cli):
    backend = FakeBackend()
    calls = []
    backend.torch.npu.npu_moe_distribute_dispatch_v2 = lambda *, x, expert_ids, **kw: calls.append((x.shape, expert_ids.shape)) or x
    case = _case("mc2_dispatch", {"bytes": 32768, "width": 4096, "top_k": 2, "e": 8, "group_size": 8}, kind="collective")
    manifest, _ = cli(_plan(case), world=8, backend=backend.torch)
    assert calls == [((2, 4096), (2, 2))] * 8
    assert manifest["cases"][0]["link_payload_bytes"] == 32768


def test_S5C16(cli):
    digests = []
    for shape in ({"bytes": 4096, "output_bytes": 4096, "group_size": 8},
                  {"bytes": 4096, "output_bytes": 4096, "group_size": 8, "input_bytes": 32768}):
        manifest, log = cli(_plan(_case("reduce_scatter", shape, kind="collective")), world=8)
        assert {size for _, event, _, size in log if event == "rs"} == {(2048, 16384)}
        assert manifest["cases"][0]["link_payload_bytes"] == 4096
        digests.append(manifest["cases"][0]["case_sha256"])
    assert digests[0] == digests[1]


def test_S5CB2(cli):
    case = _case("vector_add", {"tokens": 4, "width": 32}, timing_mode="stream_saturated", iterations=4, warmup=0)
    outcomes = []
    for forwarded in (False, True):
        torch = FakeTorch()
        native = timing.MeasurementProtocol(timing.TorchTimingRuntime(torch))
        arm = timing.StreamBlocker().calibrate(0.05, unit_host_ms=0.005)
        counts = []
        single = native.timer.measure

        def measure(enqueue, measure_once=single, **kwargs):
            return measure_once(enqueue, **kwargs)

        if forwarded:
            native.timer.measure = measure
        device = FakeBackend().torch
        add = device.add

        def timed_add(*args, clock=torch.clock, launch=add, **kwargs):
            clock.ms += 0.02
            return launch(*args, **kwargs)

        device.add = timed_add
        manifest, _ = cli(_plan(case), backend=device, protocol=native, suffix=str(forwarded),
                          options={"blocker": lambda calls=counts: calls.append(1), "blocker_receipt": arm.receipt()})
        outcomes.append((len(counts), manifest["cases"][0]["samples_count"]))
    assert outcomes == [(1, 4), (1, 4)]


def test_camodel_rejected(cli, tmp_path):
    with pytest.raises(ProfilerUsageError, match="simulated_measurement_forbidden"):
        cli(_plan(_case("vector_add", {"tokens": 1, "width": 4}, simulated=True)))
    campaign = store.CampaignStore(tmp_path / "store")
    with pytest.raises(ProfilerUsageError, match="simulated_measurement_forbidden"):
        campaign.commit_run({}, run_id="camodel", observation_rows=[{"simulated": True}], case_entries=[])


def test_gang_allocation_failure_cancels_peer_before_dispatch(cli, monkeypatch, tmp_path):
    backend = FakeBackend()
    original = runner.OperatorExecutor.build

    def build(executor, node, *, hot=False):
        if executor.context["rank"] == 2:
            raise MemoryError("injected descriptor allocation failure")
        return original(executor, node, hot=hot)

    monkeypatch.setattr(runner.OperatorExecutor, "build", build)
    with pytest.raises(ProfilerUsageError, match="bench_gang_aborted: rank 2: injected"):
        cli(_plan(_comm_case([2, 3])), world=4, backend=backend.torch)
    assert not (tmp_path / "output.json").exists()
    campaign = tmp_path / "campaign"
    assert set(campaign.rglob("*.jsonl")) <= {campaign / ".mindie_dfx" / "progress.jsonl"}
