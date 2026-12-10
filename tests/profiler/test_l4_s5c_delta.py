# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C campaign planning, control-store, CLI, and kernel regressions."""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from mindie_agent.contracts.codec import CODEC
from mindie_agent.contracts.wire import read_bench_plan, write_bench_plan
from mindie_agent.profiler.bench import campaign_runner as runner
from mindie_agent.profiler.bench import campaign_store as store
from mindie_agent.profiler.bench import planner, timing
from mindie_agent.profiler.bench.subgraph_runtime import ControlChannel, TorchJointRuntime
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    seal_raw_bench_plan,
)


@pytest.fixture
def cpu_dist(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    return pytest.importorskip("torch.distributed")


@pytest.fixture(scope="module")
def cann_cache(tmp_path_factory):
    from pwd import getpwuid

    source = Path(getpwuid(os.getuid()).pw_dir) / ".cache" / "torch_extensions"
    target = tmp_path_factory.getbasetemp() / "cann-op-builds"
    target.mkdir(exist_ok=True)
    for fingerprint in source.glob("*.compile.fprint"):
        name = fingerprint.name.removesuffix(".compile.fprint")
        builds = sorted(source.glob(f"py*/{name}/{name}.so"))
        if len(builds) == 1 and not (target / name).exists():
            output = target / name
            output.mkdir()
            shutil.copy2(builds[0], output / builds[0].name)
            shutil.copy2(fingerprint, target / fingerprint.name)
    return target


@pytest.fixture
def live(monkeypatch, tmp_path_factory, cann_cache):
    toolkit = os.environ.get("ASCEND_TOOLKIT_LATEST_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if toolkit:
        monkeypatch.syspath_prepend(str(Path(toolkit) / "python" / "site-packages"))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(cann_cache))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "triton"))
    monkeypatch.setenv(
        "TORCHINDUCTOR_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "torchinductor")
    )
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    torch, context, executor = live_operator_executor(
        allocate=False, allowed_phy_ids=(visible_live_phy_ids()[0],),
    )
    try:
        yield torch, context, executor
    finally:
        executor.reset()
        timing.close_context(context)


@pytest.fixture
def campaign(tmp_path, live):
    _, context, executor = live
    protocol = timing.MeasurementProtocol(context["runtime"], warmups=0, trials=1, repeats=2)
    runner._calibrate_context_blocker(context, auto_unit_op=True)

    def run(plan):
        return runner.run_campaign(
            plan,
            campaign_dir=tmp_path / "campaign",
            env_fingerprint=live_env_fingerprint(),
            executor=executor,
            protocol=protocol,
        )

    return run


def _preview(raw, tmp_path):
    plan_path, out_path = tmp_path / "input.json", tmp_path / "output.json"
    plan_path.write_text(json.dumps(raw), encoding="utf-8")
    assert (
        runner.main(
            [
                "--plan",
                str(plan_path),
                "--campaign-dir",
                str(tmp_path / "campaign"),
                "--output",
                str(out_path),
                "--stage",
                "auto",
                "--dry-run",
            ]
        )
        == 0
    )
    receipt = json.loads(out_path.read_text())
    assert receipt["status"] == "dry_run"
    assert receipt["case_count"] == len(raw["cases"])
    return receipt


def _compile(raw, world):
    return runner._compile_campaign(runner.normalize_plan(raw), "s1_joint", world)


def _make_v2_case(
    *,
    acq: str,
    builder: str = "rms_norm",
    shape: dict | None = None,
    dtype: str = "bf16",
    capture_mode: str = "eager",
    residency: str = "cold_hbm",
    split: str = "train",
    strides: dict | None = None,
    storage_offsets: dict | None = None,
    kind: str = "operator",
    ordered_rank_placement: list[int] | None = None,
    link_tiers: list[str] | None = None,
    upstream_abi: str = "aclnnRmsNorm",
    abi_backend: str = "cann_aclnn",
) -> dict:
    shp = dict(shape or {"tokens": 16, "width": 64})
    raw_key = {
        "sig_version": 2,
        "kind": kind,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "abi_backend": abi_backend,
        "upstream_abi": upstream_abi,
        "bench_builder": builder,
        "canonical_shapes": shp,
        "strides": strides if strides is not None else {},
        "storage_offsets": storage_offsets if storage_offsets is not None else {},
        "dtypes": {"input": dtype, "output": dtype},
        "layouts": {"input": "ND", "output": "ND"},
        "kv_allocator_block_size": None,
        "kv_kernel_block_size": None,
        "cp_kv_cache_interleave_size": None,
        "page_geometry": None,
        "per_expert_token_counts": None,
        "per_rank_token_counts": None,
        "capture_mode": capture_mode,
        "aclgraph_padded_bucket": None,
        "workspace_policy": "default",
        "stream_dependencies": [],
        "residency": residency,
        "quant_meta": {},
        "op_attrs": {},
        "ordered_rank_placement": ordered_rank_placement,
        "link_tiers": link_tiers,
        "collective_algorithm": "ring" if kind == "collective" else None,
        "split_sizes": None,
        "timed_nodes": None,
        "edges": None,
    }
    key = store.normalize_canonical_key(raw_key)
    digest = store.canonical_key_digest(key)
    return {
        "acquisition_uid": acq,
        "case_id": f"k2-{digest}",
        "canonical_key_digest": digest,
        "canonical_key": key,
        "kind": kind,
        "level": "L1",
        "boundary": "device_kernel",
        "split": split,
        "phase": "decode",
        "stage": "s0_local",
        "capture_mode": capture_mode,
        "residency": residency,
        "clock_operator": "elapsed_span",
        "work_flops": 0,
        "work_bytes": 4096,
        "nodes": [
            {
                "node_id": "n0",
                "kind": kind,
                "builder": builder,
                "op": builder,
                "dtype": dtype,
                "shape": shp,
                "upstream_abi": upstream_abi,
                "abi_backend": abi_backend,
            }
        ],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
        "identities": {},
    }


def _make_v2_plan(
    cases: list[dict], *, plan_id: str = "plan-test", reverse_index: dict | None = None
) -> dict:
    return {
        "schema": store.PLAN_V2_SCHEMA,
        "plan_id": plan_id,
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "cache_partition": "shared",
        "world_size": 1,
        "training_manifest_sha256": None,
        "timing_protocol": {"warmups": 0, "trials": 1, "repeats_per_trial": 2},
        "cases": cases,
        "reverse_index": reverse_index or {},
    }


def _case(builder, shape, *, acq="op", dtype="bf16", kind="operator", abi_name="", **fields):
    case = _make_v2_case(
        acq=acq,
        builder=builder,
        shape=shape,
        dtype=dtype,
        kind=kind,
        upstream_abi=abi_name,
        residency="warm_l2",
    )
    case.update(fields)
    return case


def _plan(*cases, **fields):
    plan = _make_v2_plan(list(cases))
    plan.update(fields)
    return seal_raw_bench_plan(plan)


def _collective(node_id, ranks=None, group=None, *, size=2):
    return {
        "node_id": node_id,
        "kind": "collective",
        "builder": "all_reduce",
        "op": "all_reduce",
        "dtype": "bf16",
        "shape": {"bytes": 4096, "group_size": size},
        **({"group_ranks": ranks} if ranks is not None else {}),
        **({"group": group} if group else {}),
    }


def _graph(pre, timed):
    return _case(
        timed["builder"],
        timed["shape"],
        boundary="composite",
        phase="prefill",
        nodes=[pre, timed],
        timed_boundary={"include": [timed["node_id"]]},
        edges=[[pre["node_id"], timed["node_id"], "stream"]],
    )


def _comm_case(ranks=None, group=None, **extra):
    node = _collective("n0", ranks, group)
    return _case("all_reduce", node["shape"], kind="collective", nodes=[node], **extra)


def test_S5C01(tmp_path, capsys):
    vector = {
        "node_id": "add",
        "builder": "vector_add",
        "dtype": "bf16",
        "shape": {"tokens": 4, "width": 32},
    }
    case = _graph(_collective("ep", [2, 3], "ep"), vector)
    raw = _plan(case, stage="s1_joint", world_size=4)
    _preview(raw, tmp_path)
    assert json.loads(capsys.readouterr().out) == {
        "status": "dry_run",
        "output": str(tmp_path / "output.json"),
    }
    gang = _compile(raw, 4)
    assert gang.world_ranks == (0, 1, 2, 3)
    assert [group.ordered_ranks for group in gang.create_order] == [(2, 3)]
    leaf = gang.case_plans[0].timed_leaves[0]
    assert leaf.member_ranks == (2, 3)
    assert leaf.rendezvous == "control"


def test_S5C02(cpu_dist):
    case = _graph(_collective("world", group="world", size=4), _collective("tp", [0, 1], "tp"))
    plan = _compile(_plan(case, stage="s1_joint", budget_s=100.0), 4).case_plans[0]
    assert [leaf.member_ranks for leaf in plan.timed_leaves] == [(0, 1), (2, 3)]
    ranks = plan.case_ranks
    shared = cpu_dist.HashStore()

    def vote(rank, *, expire=False):
        runtime = TorchJointRuntime(None, rank=rank, world_size=4)
        runtime.control = ControlChannel(shared, rank, 2.0)
        leaf = planner.timed_leaf_for_rank(plan, rank)
        cached = {"raw_sha256": leaf.id} if rank < 2 else None
        return runner._campaign_vote(
            plan, runtime, leaf.id, cached, "env", rank, time.monotonic() - 1 if expire else None
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(vote, ranks))
    assert result == [(False, False)] * 4
    assert all(shared.check([f"0,1,2,3/0/{rank}"]) for rank in ranks)
    shared = cpu_dist.HashStore()
    with ThreadPoolExecutor(max_workers=4) as pool:
        expired = list(pool.map(lambda rank: vote(rank, expire=True), ranks))
    assert expired == [(False, True)] * 4
    assert shared.check(["abort"]) is False


def test_S5C03(tmp_path):
    graph = _graph(_collective("tp", [0, 1], "tp"), _collective("world", group="world", size=4))
    del graph["canonical_key"]
    raw = seal_raw_bench_plan(
        {
            "schema": runner.PLAN_V1_SCHEMA,
            "sku": "Ascend950DT_9582",
            "stage": "s1_joint",
            "world_size": 4,
            "cases": [graph],
        }
    )
    _preview(raw, tmp_path)
    plan = _compile(raw, 4).case_plans[0]
    assert plan.timed_leaves[0].member_ranks == (0, 1, 2, 3)
    assert {group.ordered_ranks for group in plan.create_order} == {(0, 1), (2, 3), (0, 1, 2, 3)}
    assert plan.timed_leaves[0].timed_op_ids == ("world",)


def test_S5C04(cpu_dist):
    raw = _plan(_comm_case(parallel={"tp": 2}), stage="s1_joint")
    execution = _compile(raw, 4).case_plans[0]
    assert [leaf.member_ranks for leaf in execution.timed_leaves] == [(0, 1), (2, 3)]
    assert [leaf.group_id for leaf in execution.timed_leaves] == ["hccl@0,1", "hccl@2,3"]
    assert {leaf.rendezvous for leaf in execution.timed_leaves} == {"same_stream_all_reduce"}
    shared = cpu_dist.HashStore()

    def reduce(rank):
        leaf = planner.timed_leaf_for_rank(execution, rank)
        runtime = TorchJointRuntime(None, rank=rank, world_size=4)
        runtime.control = ControlChannel(shared, rank, 2.0)
        return runner._reduce_collective_repeats(
            [("eager", True, 0, 0, 21.0 + rank)],
            rank=rank,
            part_ranks=leaf.member_ranks,
            world_size=4,
            runtime=runtime,
            case_group=None,
            group_id=leaf.group_id,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(reduce, execution.case_ranks))
    assert [rows[0][4] for rows, _, _ in results] == [22.0, 22.0, 24.0, 24.0]
    assert all(not incomplete for _, _, incomplete in results)
    assert results[0][1] == {"0": 21.0, "1": 22.0}
    assert results[2][1] == {"2": 23.0, "3": 24.0}


def test_S5C05(tmp_path):
    case = _comm_case()
    case["canonical_key"]["ordered_rank_placement"] = [2, 3]
    wire = write_bench_plan(
        read_bench_plan(json.dumps(_plan(_reseal(case), world_size=4)).encode())
    )
    raw = json.loads(wire)
    _preview(raw, tmp_path)
    gang = _compile(raw, 4)
    assert [leaf.member_ranks for leaf in gang.case_plans[0].timed_leaves] == [(2, 3)]
    assert {group.ordered_ranks for group in gang.create_order} == {(2, 3)}


def test_S5C06(tmp_path):
    first = _comm_case([2, 3], "ep")
    raw = _plan(first, stage="s1_joint")
    compiled = _compile(raw, 4).case_plans[0]
    leaf = compiled.timed_leaves[0]
    env = live_env_fingerprint()
    env_id = env["env_fingerprint_id"]
    execution_sha = CODEC.digest("profiler-execution-plan", compiled)
    campaign = store.CampaignStore(tmp_path / "store")
    receipt = {
        "case_id": first["case_id"],
        "canonical_key_digest": first["canonical_key_digest"],
        "execution_sha256": execution_sha,
        "leaf_id": leaf.id,
        "participating_ranks": [2, 3],
        "boundary": "device_kernel",
        "residency": "warm_l2",
        "capture_mode": "eager",
        "status": "ok",
        "qualified": True,
        "observed_clock_mhz": 1650.0,
    }
    campaign.commit_run(
        env, run_id="first", case_entries=[receipt], observation_rows=[], nominal_clock_mhz=1650.0
    )

    def lookup(environment, ranks):
        return campaign.lookup(
            environment,
            first["canonical_key_digest"],
            "eager",
            "warm_l2",
            execution_sha256=execution_sha,
            leaf_id=leaf.id,
            participating_ranks=ranks,
        )

    hit = lookup(env_id, (2, 3))
    assert hit["cache_status"] == "hit"
    assert hit["participating_ranks"] == [2, 3]
    assert lookup(env_id, (1, 3)) is None
    other = live_env_fingerprint(explicit_va_commit="different-binding")
    assert lookup(other["env_fingerprint_id"], (2, 3)) is None


@pytest.mark.live_npu
def test_S5C07(campaign):
    case = _case(
        "causal_conv1d_fn",
        {"tokens": 64, "width": 1024},
        abi_name="aclnnCausalConv1d",
        boundary="composite",
        phase="prefill",
        nodes=[],
    )
    manifest = campaign(_plan(case))
    assert manifest["blocked_cases"] == [], manifest["blocked_cases"]
    row = manifest["cases"][0]
    assert row["boundary"] == "composite"
    assert row["actual_executed_shape"]["tokens"] == 64
    assert row["actual_executed_shape"]["width"] == 1024
    assert row["actual_executed_shape"]["conv_mode"] == "prefill"


@pytest.mark.live_npu
def test_S5C08(live):
    torch, context, executor = live
    case = _case(
        "vector_pack_indices", {"rows": 16, "topk": 2048}, abi_name="_prepare_local_sort_inputs"
    )
    [normalized] = runner.normalize_plan(_plan(case))["cases"]
    [node] = normalized["nodes"]
    executor.begin_case(normalized)
    keys, values = executor.launch(node)
    torch.npu.synchronize()
    actual = context["_actual_shape"]["node_shapes"][node["node_id"]]
    assert actual["pack_kernel"] == "_prepare_local_sort_inputs"
    assert actual["rows"] == 16
    assert actual["topk"] == 2048
    assert keys.shape == values.shape == (16, 1, 2048)


@pytest.mark.live_npu
def test_S5C09(campaign):
    cases = [
        _case(
            "vector_pack_indices",
            {"rows": 16, "topk": 2048, "world_size": 2},
            abi_name="_pack_sorted_candidates",
            acq=dtype,
            dtype=dtype,
        )
        for dtype in ("fp16", "bf16")
    ]
    manifest = campaign(_plan(*cases))
    assert [row["acquisition_uid"] for row in manifest["cases"]] == ["bf16"]
    assert (
        "score_dtype_unsupported:fp16" in manifest["blocked_cases"][0]["unmodeled_hint"]["reason"]
    )


@pytest.mark.live_npu
def test_S5C10(campaign):
    cases = [
        _case("indexer_quant_cache", {"tokens": 256, "width": 132}, dtype="fp8_e4m3", acq="idx"),
        _case(
            "mla_prolog_v3",
            {"tokens": 1, "heads": 16, "q_lora_rank": 1536, "width": 7680, "block_size": 128},
            acq="mla",
        ),
    ]
    manifest = campaign(_plan(*cases))
    assert "width_unsupported:132" in manifest["blocked_cases"][0]["unmodeled_hint"]["reason"]
    assert manifest["cases"][0]["acquisition_uid"] == "mla"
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


@pytest.mark.live_npu
def test_S5C11(campaign, tmp_path):
    case = _quant_case("bf16", act=True)
    case["nodes"][0]["dtypes"] = {"weight_scale": "fp32"}
    with pytest.raises(ProfilerUsageError, match="bench_effective_key_mismatch"):
        _preview(_plan(case), tmp_path)
    case["canonical_key"]["dtypes"]["weight_scale"] = "fp32"
    manifest = campaign(_plan(_reseal(case)))
    assert manifest["blocked_cases"] == [], manifest["blocked_cases"]
    assert manifest["cases"][0]["actual_executed_shape"]["weight_scale_dtype"] == "fp32"


@pytest.mark.live_npu
def test_S5C12(campaign):
    case = _quant_case("uint64")
    receipt = campaign(_plan(case))
    assert receipt["blocked_cases"] == []
    assert receipt["cases"][0]["actual_executed_shape"]["weight_scale_dtype"] == "uint64"


@pytest.mark.live_npu
def test_S5C13(campaign):
    case = _case(
        "key_pool",
        {"tokens": 7, "sequences": 2, "q_len": 4, "width": 4096, "context_len": 0},
        phase="prefill",
    )
    receipt = campaign(_plan(case))
    assert receipt["blocked_cases"] == []
    realized = receipt["cases"][0]["actual_executed_shape"]
    assert realized["kv_lens"] == [4, 3]
    assert realized["pooled_rows"] == 1
    assert realized["q_len"] == 4
    assert realized["start_positions"] == [0, 0]


def test_S5C14():
    case = _comm_case([0, 1], link_payload_bytes=4096, hbm_bytes=8192, work_bytes=12288)
    raw = _plan(case, stage="s1_joint", world_size=2)
    normalized = runner.normalize_plan(raw)["cases"][0]
    assert _compile(raw, 2).case_plans[0].timed_leaves[0].member_ranks == (0, 1)
    assert runner._link_payload_bytes(normalized, normalized["nodes"][0]) == 4096
    assert (normalized["hbm_bytes"], normalized["work_bytes"]) == (8192, 12288)


def test_S5C15():
    shape = {"bytes": 32768, "width": 4096, "top_k": 2, "e": 8, "group_size": 8}
    case = _case("mc2_dispatch", shape, kind="collective")
    raw = _plan(case, stage="s1_joint", world_size=8)
    gang = _compile(raw, 8)
    assert gang.case_plans[0].timed_leaves[0].member_ranks == tuple(range(8))
    normalized = runner.normalize_plan(raw)["cases"][0]
    assert runner._link_payload_bytes(normalized, normalized["nodes"][0]) == 32768
    assert normalized["nodes"][0]["shape"] == shape


def test_S5C16():
    digests = []
    for shape in (
        {"bytes": 4096, "output_bytes": 4096, "group_size": 8},
        {"bytes": 4096, "output_bytes": 4096, "group_size": 8, "input_bytes": 32768},
    ):
        case = _case("reduce_scatter", shape, kind="collective")
        raw = _plan(case, stage="s1_joint", world_size=8)
        normalized = runner.normalize_plan(raw)["cases"][0]
        execution = _compile(raw, 8).case_plans[0]
        assert execution.timed_leaves[0].member_ranks == tuple(range(8))
        assert runner._link_payload_bytes(normalized, normalized["nodes"][0]) == 4096
        digests.append(execution.case_sha256)
    assert digests[0] == digests[1]


@pytest.mark.live_npu
def test_S5CB2(campaign):
    case = _case(
        "vector_add",
        {"tokens": 4, "width": 128},
        timing_mode="stream_saturated",
        iterations=4,
        warmup=0,
    )
    manifest = campaign(_plan(case))
    assert manifest["blocked_cases"] == [], manifest["blocked_cases"]
    assert manifest["cases"][0]["samples_count"] == 4
    assert manifest["cases"][0]["timing_mode"] == "stream_saturated"


def test_camodel_rejected(tmp_path):
    with pytest.raises(ProfilerUsageError, match="simulated_measurement_forbidden"):
        _preview(_plan(_case("vector_add", {"tokens": 1, "width": 4}, simulated=True)), tmp_path)
    campaign = store.CampaignStore(tmp_path / "store")
    with pytest.raises(ProfilerUsageError, match="simulated_measurement_forbidden"):
        campaign.commit_run(
            {}, run_id="camodel", observation_rows=[{"simulated": True}], case_entries=[]
        )


def test_gang_allocation_failure_cancels_peer_before_dispatch(cpu_dist, tmp_path):
    shared = cpu_dist.HashStore()
    waiting = ControlChannel(shared, 3, 2.0)
    aborting = ControlChannel(shared, 2, 2.0)
    store.CampaignStore(tmp_path / "campaign")
    with ThreadPoolExecutor(max_workers=1) as pool:
        peer = pool.submit(waiting.gather, (2, 3), "prepared")
        aborting.abort("descriptor allocation failure")
        with pytest.raises(
            ProfilerUsageError, match="bench_gang_aborted: rank 2: descriptor allocation failure"
        ):
            peer.result(timeout=2.0)
    assert shared.check(["2,3/0/2"]) is False
    assert shared.check(["2,3/0/3"]) is True
    assert not (tmp_path / "output.json").exists()
    assert not list((tmp_path / "campaign").rglob("*.jsonl"))
