# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sealed campaign contracts, store and fabric receipts, and live qualification."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench import (
    abi,
    abi_portable,
    campaign_runner,
    campaign_store,
    env_fingerprint,
    operators,
    timing,
)
from mindie_agent.profiler.bench.observations import observation_row_v2
from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    seal_raw_bench_plan,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "bench_matrix" / "v2_contract_golden.json"


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _protocol(context):
    return timing.MeasurementProtocol(context["runtime"], warmups=0, trials=1, repeats=2)


def _host_protocol(*, smoke=False):
    runtime = timing.TorchTimingRuntime(None, allow_cpu_smoke=smoke)
    return timing.MeasurementProtocol(runtime, warmups=0, trials=1, repeats=2)


def _store_cases(store, fingerprint, plan, run_id, samples, **overrides):
    """Publish explicit observation fixtures through the production journal and index writer."""
    normalized = campaign_runner.normalize_plan(plan)
    compiled = campaign_runner._compile_campaign(normalized, normalized["stage"], 1)
    entries, observations = [], []
    for case, execution in zip(normalized["cases"], compiled.case_plans, strict=True):
        leaf = campaign_runner.timed_leaf_for_rank(execution, 0)
        digest = case["canonical_key_digest"]
        entry = {
            "case_id": case["case_id"], "canonical_key_digest": digest,
            "acquisition_uid": case["acquisition_uid"], "status": "ok", "qualified": True,
            "residency": case["residency"], "capture_mode": case["capture_mode"],
            "observed_clock_mhz": fingerprint["observed_clock_mhz"], "p50_us": samples,
            "measured_in_run_id": run_id, "clock_operator": timing.CLOCK_OPERATOR_ELAPSED_SPAN,
            "leaf_id": leaf.id, "participating_ranks": list(leaf.member_ranks),
            "execution_sha256": campaign_runner.CODEC.digest("profiler-execution-plan", execution),
            **overrides,
        }
        entries.append(entry)
        observations.append(observation_row_v2(
            env_fingerprint_id=fingerprint["env_fingerprint_id"], canonical_key_digest=digest,
            acquisition_uid=case["acquisition_uid"], observed_clock_mhz=fingerprint["observed_clock_mhz"],
            clock_operator=entry["clock_operator"], capture_mode=case["capture_mode"],
            plan_id=plan["plan_id"], case={
                **case, "hardware": plan["sku"], "implementation": case["canonical_key"]["upstream_abi"],
                "shape": case["canonical_key"]["canonical_shapes"],
                "dtype": case["canonical_key"]["dtypes"]["input"],
                "layout": case["canonical_key"]["layouts"]["input"],
            }, run_id=run_id, split=case["split"],
            execution={"mode": case["capture_mode"]}, boundary="device_kernel", timing_mode="eager", residency=case["residency"],
            trial=0, repeat_index=0, duration_ms=samples / 1000,
            source=f"capture://bench/fixture/{run_id}", qualified=entry["qualified"],
            sku=plan["sku"], cold_coverage_verified=True,
        ))
        observations[-1]["timer_source"] = entry.get("timer_source", "device_event")
    return store.commit_run(fingerprint, run_id=run_id, observation_rows=observations, case_entries=entries)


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
    key = campaign_store.normalize_canonical_key(raw_key)
    digest = campaign_store.canonical_key_digest(key)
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
        "nodes": [{
            "node_id": "n0",
            "kind": kind,
            "builder": builder,
            "op": builder,
            "dtype": dtype,
            "shape": shp,
            "upstream_abi": upstream_abi,
            "abi_backend": abi_backend,
        }],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
        "identities": {},
    }


def _make_v2_plan(cases: list[dict], *, plan_id: str = "plan-test", reverse_index: dict | None = None) -> dict:
    return seal_raw_bench_plan({
        "schema": campaign_store.PLAN_V2_SCHEMA,
        "plan_id": plan_id,
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "cache_partition": "shared",
        "world_size": 1,
        "training_manifest_sha256": None,
        "cases": cases,
        "reverse_index": reverse_index or {},
    })


def _compile_case(case, world_size, *, stage="s1_joint"):
    from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_wire_case

    return compile_wire_case(case, world_size, stage=stage, caps=BackendCapabilities())


def _group_handles(plans, rank):
    return {
        group.id: group.ordered_ranks
        for plan in plans for group in plan.create_order if rank in group.members
    }


def test_v2_contract_golden_byte_identical_parity():
    golden = _load_golden()
    for sample in golden["canonical_key_samples"]:
        normalized = campaign_store.normalize_canonical_key(sample["key"])
        encoded = campaign_store.canonical_json(normalized).decode("utf-8")
        assert encoded == sample["canonical_json"], sample["name"]
        assert campaign_store.canonical_key_digest(sample["key"]) == sample["canonical_key_digest"]
        assert campaign_store.canonical_case_id(sample["key"]) == sample["case_id"]

    env_doc = golden["campaign_manifest_v1"]["version_fingerprint"]
    assert env_fingerprint.compute_env_fingerprint_id(env_doc) == env_doc["env_fingerprint_id"]

    assert campaign_store.verify_seal(golden["bench_plan_v2"], "plan_sha256") is True
    assert campaign_store.verify_seal(golden["campaign_manifest_v1"], "campaign_sha256") is True

    case0 = dict(golden["campaign_manifest_v1"]["cases"][0])
    assert campaign_store.verify_case_raw_sha256(case0) is True
    case0_hit = {**case0, "cache_status": "hit", "split": "train"}
    assert campaign_store.verify_case_raw_sha256(case0_hit) is True


def test_env_fingerprint_version_agnostic_cann_va_tiers_and_jitter_exclusion(tmp_path):
    for ver in ("8.5.0", "9.3.RC1", "9.4.0", "10.1.RC2"):
        root = tmp_path / f"cann-{ver}"
        info = root / "aarch64-linux" / "ascend_toolkit_install.info"
        info.parent.mkdir(parents=True)
        info.write_text(f"version={ver}\ninnerversion=V100R001-{ver}\n", encoding="utf-8")
        pkg = root / "opp" / "ops_transformer" / "version.info"
        pkg.parent.mkdir(parents=True)
        pkg.write_text(f"Version={ver}\n", encoding="utf-8")
        probed = env_fingerprint.probe_cann_version(cann_root=root, environ={}, host_machine="aarch64")
        assert probed["cann_version"] == ver
        assert probed["cann_innerversion"] == f"V100R001-{ver}"
        assert probed["cann_packages"]["ops_transformer"] == ver

    assert env_fingerprint.probe_va_commit(explicit_va_commit="deadbeef1234") == "deadbeef1234"
    # Use an isolated Python interpreter so installed vLLM-Ascend metadata cannot mask either tier.
    repo = Path(__file__).resolve().parents[2]
    wheel_metadata = tmp_path / "vllm_ascend-0.9.1.dist-info"
    wheel_metadata.mkdir()
    (wheel_metadata / "METADATA").write_text("Name: vllm-ascend\nVersion: 0.9.1\n", encoding="utf-8")
    code = (
        "import sys; from mindie_agent.profiler.bench.env_fingerprint import probe_va_commit; "
        "print(probe_va_commit(va_repo_root=sys.argv[1])); "
        "sys.path.insert(0, sys.argv[2]); print(probe_va_commit(va_repo_root=sys.argv[1]))"
    )
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-S", "-c", code, str(tmp_path / "missing"), str(tmp_path)),
        cwd=repo, deadline=Deadline.from_timeout(5),
    ))
    assert result.exit_code == 0, result.stderr
    assert result.stdout.decode().splitlines() == ["absent", "wheel:0.9.1"]

    base_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        cann_root=tmp_path / "cann-9.3.RC1",
        explicit_va_commit="commitA",
        observed_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
        home="/home/alice",
    )
    jitter_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        cann_root=tmp_path / "cann-9.3.RC1",
        explicit_va_commit="commitA",
        observed_clock_mhz=1642.0,
        clock_source="torch_npu_clock_rate",
        physical_id=7,
        environ={},
        home="/home/bob",
    )
    bumped_cann_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        cann_root=tmp_path / "cann-9.4.0",
        explicit_va_commit="commitA",
        observed_clock_mhz=1650.0,
        environ={},
    )
    assert base_fp["env_fingerprint_id"] == jitter_fp["env_fingerprint_id"]
    assert base_fp["env_fingerprint_id"] != bumped_cann_fp["env_fingerprint_id"]
    serialized = json.dumps(base_fp)
    assert "/home/alice" not in serialized and "/dev/davinci" not in serialized


def test_canonical_key_distinguishes_strides_offsets_and_rejects_forbidden_keys():
    c1 = _make_v2_case(acq="a1", builder="matmul", shape={"m": 64, "n": 64, "k": 64}, strides={"b": [64, 1]})
    c2 = _make_v2_case(acq="a2", builder="matmul", shape={"m": 64, "n": 64, "k": 64}, strides={"b": [1, 64]})
    c3 = _make_v2_case(acq="a3", builder="matmul", shape={"m": 64, "n": 64, "k": 64}, strides={"b": [64, 1]}, storage_offsets={"b": 128})
    assert len({c1["canonical_key_digest"], c2["canonical_key_digest"], c3["canonical_key_digest"]}) == 3

    for bad_field in ("model_id", "layer_idx", "split", "run_id", "predicted_us", "sim_reference"):
        bad = {**c1["canonical_key"], bad_field: "leak"}
        with pytest.raises(ProfilerUsageError, match="bench_canonical_key_forbidden_field"):
            campaign_store.normalize_canonical_key(bad)

    with pytest.raises(ProfilerUsageError, match="bench_canonical_key_unknown_field"):
        campaign_store.normalize_canonical_key({**c1["canonical_key"], "surprise_field": 1})


def test_incremental_delta_cache_hits_immutable_shards_and_never_overwrite_qualified(tmp_path):
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", explicit_va_commit="va-1",
        observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    c_a = _make_v2_case(acq="acq-a", shape={"tokens": 16, "width": 64})
    c_b = _make_v2_case(acq="acq-b", shape={"tokens": 32, "width": 64})
    c_c = _make_v2_case(acq="acq-c", shape={"tokens": 64, "width": 64})
    plan1 = _make_v2_plan([c_a, c_b], plan_id="plan-1")
    camp_dir = tmp_path / "campaign"
    store = campaign_store.CampaignStore(camp_dir)
    first = _store_cases(store, env_fp, plan1, "run-01", 25.0)
    assert first["record_count"] == 2
    shard1_sha = first["observations_sha256"]
    existing = store.load_index(env_fp["env_fingerprint_id"])["entries"]
    original_by_case = {entry["case_id"]: entry for entry in existing.values()}
    m2 = campaign_runner.run_campaign(plan1, campaign_dir=camp_dir, env_fingerprint=env_fp, run_id="run-02")
    assert campaign_store.verify_seal(m2, "campaign_sha256") is True
    assert m2["executed_case_count"] == 0 and m2["cache_hit_count"] == 2
    assert all(c["cache_status"] == "hit" for c in m2["cases"])
    assert [c["raw_sha256"] for c in m2["cases"]] == [
        original_by_case[c["case_id"]]["raw_sha256"] for c in (c_a, c_b)
    ]
    assert [c["acquisition_uid"] for c in m2["cases"]] == ["acq-a", "acq-b"]
    assert all(campaign_store.verify_case_raw_sha256(c) for c in m2["cases"])
    plan3 = _make_v2_plan([c_a, c_b, c_c], plan_id="plan-3")
    with pytest.raises(ProfilerUsageError, match="bench_runner_requires_executor_and_protocol"):
        campaign_runner.run_campaign(plan3, campaign_dir=camp_dir, env_fingerprint=env_fp, run_id="run-03")
    delta = _store_cases(store, env_fp, _make_v2_plan([c_c]), "run-03", 32.0)
    assert delta["record_count"] == 1
    m3 = campaign_runner.run_campaign(plan3, campaign_dir=camp_dir, env_fingerprint=env_fp)
    assert m3["executed_case_count"] == 0 and m3["cache_hit_count"] == 3
    assert [entry["measured_in_run_id"] for entry in m3["cases"]] == ["run-01", "run-01", "run-03"]
    assert len(m3["run_shards"]) == 2
    assert m3["run_shards"][0]["observations_sha256"] == shard1_sha
    assert campaign_store.stream_shards_sha256(store.bucket_dir(env_fp["env_fingerprint_id"]),
                                              [first["shard_relpath"]]) == shard1_sha
    with pytest.raises(ProfilerUsageError, match="bench_run_shard_already_exists"):
        _store_cases(store, env_fp, plan1, "run-01", 99.0)
    _store_cases(store, env_fp, plan1, "run-04", 99.0, qualified=False,
                 timer_source="perf_counter_host_fallback")
    original = original_by_case[c_a["case_id"]]
    hit = store.lookup(
        env_fp["env_fingerprint_id"], c_a["canonical_key_digest"], "eager", "cold_hbm",
        execution_sha256=original["execution_sha256"], leaf_id=original["leaf_id"],
        participating_ranks=original["participating_ranks"],
    )
    assert hit is not None and hit["qualified"] is True and hit["measured_in_run_id"] == "run-01"
    assert hit["p50_us"] == 25.0


def test_prediction_stripping_outbound_gate_and_heldout_training_manifest(tmp_path):
    with pytest.raises(ProfilerUsageError, match="bench_receipt_forbidden_prediction_keys"):
        abi_portable.portable_receipt({"predicted_us": 12.0, "status": "ok"})

    c_train = _make_v2_case(acq="acq-t", shape={"tokens": 16, "width": 64}, split="train")
    c_held = _make_v2_case(acq="acq-h", shape={"tokens": 16, "width": 64}, split="heldout")
    plan = _make_v2_plan([c_held], plan_id="heldout-plan")
    plan_with_ref = campaign_store.seal_payload(
        {**plan, "sim_reference": {"predicted_us": 10.0}}, "plan_sha256",
    )

    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    train_manifest = {"canonical_key_digests": [c_train["canonical_key_digest"]]}
    manifest = campaign_runner.run_campaign(
        plan_with_ref,
        campaign_dir=tmp_path / "heldout-camp",
        env_fingerprint=env_fp,
        training_manifest=train_manifest,
    )
    assert "sim_reference" not in json.dumps(manifest)
    assert manifest["cases"] == []
    assert len(manifest["blocked_cases"]) == 1
    assert manifest["blocked_cases"][0]["status"] == "blocked"
    assert "heldout_training_overlap" in manifest["blocked_cases"][0]["reason"]


def test_cold_eviction_traced_busy_union_and_thermal_clock_gating():
    intervals = [(0.0, 10.0), (5.0, 18.0), (20.0, 25.0)]
    proto = _host_protocol(smoke=True)
    matched = proto.run(lambda: sum(range(128)), case_id="matched", timing_modes=("eager",),
                        traced_intervals_us=[intervals, intervals])
    assert matched["clock_operator"] == timing.CLOCK_OPERATOR_BUSY_UNION
    assert matched["traced_interval_verified"] is True
    assert matched["modes"]["eager"]["p50_us"] == pytest.approx(23.0)
    assert matched["qualified"] is False
    unmatched = proto.run(lambda: sum(range(128)), case_id="unmatched", timing_modes=("eager",),
                          traced_intervals_us=intervals)
    assert unmatched["clock_operator"] == timing.CLOCK_OPERATOR_ELAPSED_SPAN
    assert unmatched["traced_interval_verified"] is False
    assert unmatched["qualified"] is False
    ok, reason = env_fingerprint.validate_clock_band(1650.0, nominal_clock_mhz=1650.0)
    assert ok and reason is None
    ok, reason = env_fingerprint.validate_clock_band(1100.0, nominal_clock_mhz=1650.0)
    assert ok is False and reason == "clock_thermally_throttled:1100.0<1485.0"


@pytest.mark.live_npu
@pytest.mark.parametrize("clock,l2_bytes,qualified", [(1650.0, None, False), (1650.0, 1024, True), (1100.0, 1024, False)])
def test_cold_campaign_receipt_tracks_eviction_and_clock(tmp_path, clock, l2_bytes, qualified):
    _, context, executor = live_operator_executor(l2_bytes=None)
    case = _make_v2_case(acq="acq-cold", shape={"tokens": 16, "width": 128})
    case.update(warmup=0, iterations=2, timing_mode="eager")
    receipt = campaign_runner.run_campaign(
        _make_v2_plan([case]), campaign_dir=tmp_path, env_fingerprint=live_env_fingerprint(observed_clock_mhz=clock),
        executor=executor, protocol=_protocol(context), l2_bytes=l2_bytes, nominal_clock_mhz=1650.0,
    )
    assert receipt["blocked_cases"] == [], receipt
    [entry] = receipt["cases"]
    assert entry["cold_coverage_verified"] is (l2_bytes is not None)
    assert entry["qualified"] is qualified, entry
    assert entry["clock_operator"] == timing.CLOCK_OPERATOR_ELAPSED_SPAN
    assert entry["traced_interval_verified"] is False
    if clock < 1650:
        assert any("clock_thermally_throttled" in reason for reason in entry["unqualified_reasons"])


def test_multinode_collective_topology_guard_and_torchrun_builder(tmp_path):
    inter_case = _make_v2_case(
        acq="acq-inter",
        builder="all_reduce",
        shape={"bytes": 1024, "group_size": 16},
        kind="collective",
        ordered_rank_placement=list(range(16)),
        link_tiers=["inter_node"],
        upstream_abi="hcclAllReduce",
        abi_backend="hccl_mc2",
    )
    plan = _make_v2_plan([inter_case], plan_id="s1-inter")
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    manifest = campaign_runner.run_campaign(
        plan, campaign_dir=tmp_path / "s1", env_fingerprint=env_fp,
        world_size=16, nnodes=1, master_addr="127.0.0.1",
    )
    assert manifest["cases"] == []
    assert manifest["blocked_cases"][0]["status"] == "unsupported"
    assert "inter_node_requires_multi_node_rendezvous" in manifest["blocked_cases"][0]["reason"]

    with pytest.raises(ProfilerUsageError, match="bench_multinode_master_addr_required"):
        campaign_runner.build_torchrun_command(
            plan_path="p.json", campaign_dir="c", world_size=16, nnodes=2, master_addr="127.0.0.1",
        )
    cmd = campaign_runner.build_torchrun_command(
        plan_path="p.json", campaign_dir="c", world_size=16, nnodes=2, node_rank=1, master_addr="192.0.2.1",
    )
    assert "--nnodes=2" in cmd and "--nproc-per-node=8" in cmd and "--master-addr=192.0.2.1" in cmd


@pytest.mark.live_npu
def test_guarded_abi_rejection_and_multiset_conservation(tmp_path):
    _, context, executor = live_operator_executor(l2_bytes=None)
    c_reject = _make_v2_case(
        acq="acq-rej", builder="totally_missing_kernel_op", shape={"tokens": 8, "width": 16},
        split="abi_rejection", upstream_abi="aclnnDoesNotExist",
    )
    c_unexpected = _make_v2_case(
        acq="acq-pass", builder="rms_norm", shape={"tokens": 8, "width": 16}, split="abi_rejection",
    )
    c_normal = _make_v2_case(acq="acq-ok", builder="rms_norm", shape={"tokens": 16, "width": 32}, split="train")
    plan = _make_v2_plan([c_reject, c_unexpected, c_normal], plan_id="rej-plan")
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    manifest = campaign_runner.run_campaign(
        plan, campaign_dir=tmp_path / "rej", env_fingerprint=env_fp,
        executor=executor, protocol=_protocol(context), l2_bytes=1024, nominal_clock_mhz=1650.0,
    )
    assert len(manifest["cases"]) == 1
    assert len(manifest["blocked_cases"]) == 1
    assert len(manifest["worker_diagnostics"]) == 1
    assert len(manifest["cases"]) + len(manifest["blocked_cases"]) + len(manifest["worker_diagnostics"]) == 3
    rej = manifest["blocked_cases"][0]
    assert rej["status"] == "abi_rejected" and rej["abi_rejected"] is True
    assert rej["abi_error"] and rej["stats_us"] is None and rej["measured_ns"] is None
    assert isinstance(rej["rank"], int) and not isinstance(rej["rank"], bool)


def test_bench_package_has_zero_mindie_sim_imports():
    bench_dir = Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler" / "bench"
    offenders = []
    for py_file in sorted(bench_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mindie_sim" or alias.name.startswith('mindie_agent.sim.'):
                        offenders.append((py_file.name, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "mindie_agent.sim" or node.module.startswith("mindie_agent.sim.")
            ):
                offenders.append((py_file.name, node.lineno, node.module))
    assert offenders == []


def test_astra_p1_hardening_regressions(tmp_path):
    # 1. 4-part dotted CANN version preserved through portable_receipt and env_fingerprint_id parity
    croot = tmp_path / "cann-9.0.0.2"
    info = croot / "aarch64-linux" / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("version=9.0.0.2\ninnerversion=V100R001C10\n", encoding="utf-8")
    fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", cann_root=croot,
        explicit_va_commit="va1", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    assert fp["cann_version"] == "9.0.0.2"
    assert fp["env_fingerprint_id"] == env_fingerprint.compute_env_fingerprint_id(fp)

    # 2. Legacy v1 timed windows include=["a"] vs include=["b"] do not alias
    v1_base = {
        "nodes": [
            {"node_id": "a", "kind": "operator", "builder": "rms_norm", "dtype": "bf16", "shape": {"tokens": 8, "width": 16}},
            {"node_id": "b", "kind": "operator", "builder": "rms_norm", "dtype": "bf16", "shape": {"tokens": 8, "width": 16}},
        ],
        "edges": [{"from": "a", "to": "b", "kind": "data"}],
    }
    ka = campaign_store.synthesize_canonical_key_from_v1_case({**v1_base, "timed_boundary": {"include": ["a"]}}, sku="Ascend950DT_9582")
    kb = campaign_store.synthesize_canonical_key_from_v1_case({**v1_base, "timed_boundary": {"include": ["b"]}}, sku="Ascend950DT_9582")
    assert campaign_store.canonical_key_digest(ka) != campaign_store.canonical_key_digest(kb)

    # 3. Non-contiguous stride rejected cleanly instead of falsely qualifying as contiguous
    strided = _make_v2_case(acq="acq-s", builder="rms_norm", shape={"tokens": 16, "width": 64}, strides={"x": [1, 16]})
    strided_plan = _make_v2_plan([strided], plan_id="strided-plan")
    m_strided = campaign_runner.run_campaign(
        strided_plan, campaign_dir=tmp_path / "strided", env_fingerprint=fp,
        executor=OperatorExecutor(None, {}), protocol=_host_protocol(),
    )
    assert m_strided["cases"] == []
    assert m_strided["blocked_cases"][0]["status"] == "unsupported"

    # 4. Sealed training_manifest_sha256 enforced fail-closed
    case = _make_v2_case(acq="acq-tm", shape={"tokens": 16, "width": 64}, split="heldout")
    sealed_tm_plan = campaign_store.seal_payload({
        **_make_v2_plan([case], plan_id="tm-plan"),
        "training_manifest_sha256": "a" * 64,
    }, "plan_sha256")
    with pytest.raises(ProfilerUsageError, match="bench_training_manifest_sha256_mismatch"):
        campaign_runner.run_campaign(
            sealed_tm_plan, campaign_dir=tmp_path / "tm", env_fingerprint=fp,
        )

    # 5. Loopback rdzv_endpoint refused for multi-node
    with pytest.raises(ProfilerUsageError, match="bench_multinode_master_addr_required"):
        campaign_runner.build_torchrun_command(
            plan_path="p.json", campaign_dir="c", world_size=16, nnodes=2,
            rdzv_endpoint="127.0.0.1:29500",
        )

    # 6. Throttled first run does not poison baseline_clock_mhz
    throttled_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", cann_root=croot,
        explicit_va_commit="va1", observed_clock_mhz=1100.0, clock_source="npu-smi_cur_freq_mhz", environ={},
    )
    store = campaign_store.CampaignStore(tmp_path / "clk-store")
    store.ensure_bucket(throttled_fp, nominal_clock_mhz=1650.0)
    assert store.load_index(throttled_fp["env_fingerprint_id"])["baseline_clock_mhz"] is None

    # 7. Real MeasurementProtocol computes per-repeat busy_union samples (20 us, not 30 us span)
    proto = _host_protocol(smoke=True)

    def step():
        return sum(range(128))

    rec_traced = proto.run(
        step, case_id="bu-1", timing_modes=("eager",),
        traced_intervals_us=[[(0.0, 10.0), (20.0, 30.0)], [(0.0, 10.0), (20.0, 30.0)]],
    )
    assert rec_traced["clock_operator"] == timing.CLOCK_OPERATOR_BUSY_UNION
    assert rec_traced["traced_interval_verified"] is True
    assert rec_traced["modes"]["eager"]["p50_us"] == pytest.approx(20.0)
    rec_unmatched = proto.run(step, case_id="bu-2", timing_modes=("eager",), traced_intervals_us=[(0.0, 10.0), (20.0, 30.0)])
    assert rec_unmatched["clock_operator"] == timing.CLOCK_OPERATOR_ELAPSED_SPAN
    assert rec_unmatched["traced_interval_verified"] is False


def test_builder_export_determinism_zero_legacy_refs_and_dev_zero_ctx(capsys, tmp_path):
    import hashlib

    assert abi.main(["--export-builders"]) == 0
    out_a = capsys.readouterr().out
    assert abi.main(["--export-builders"]) == 0
    out_b = capsys.readouterr().out
    assert out_a == out_b
    catalog = json.loads(out_a)
    assert catalog["schema"] == operators.BUILDERS_CATALOG_SCHEMA
    assert catalog["registry_schema"] == "mindie-op-abi-registry/3"
    assert catalog["builder_count"] == 128 == len(operators.BUILDER_SPECS)
    assert catalog["backends"] == list(operators.HARDWARE_USABLE_ABI_BACKENDS)
    assert isinstance(catalog["builders"], list)
    assert [item["builder_id"] for item in catalog["builders"]] == sorted(operators.BUILDER_SPECS)
    builder_ids = list(catalog["builders_by_id"].keys())
    assert builder_ids == sorted(operators.BUILDER_SPECS)
    # Independent frozen SHA-256 lock of the unified v3 builder catalog export
    canon_bytes = json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon_bytes).hexdigest() == "6b10072c1a1754e2f14efe8851260dcf97f9405fb81d2646d966de90c8ecc360"

    repo_root = Path(__file__).resolve().parents[2]
    retired_files = (
        repo_root / "mindie_agent" / "profiler" / ("sim_bridge" + "_cells.py"),
        repo_root / "mindie_agent" / "profiler" / ("sim_bridge" + "_case.py"),
        repo_root / "mindie_agent" / "profiler" / ("sim_bridge" + "_native_obs.py"),
        repo_root / "mindie_agent" / "profiler" / ("sim_bridge" + "_predict.py"),
        repo_root / "mindie_agent" / "profiler" / "bench" / ("bench_archetype" + "_subgraphs.py"),
    )
    assert [str(p) for p in retired_files if p.exists()] == []
    retired_tokens = (
        "sim_bridge" + "_cells",
        "sim_bridge" + "_case",
        "sim_bridge" + "_native_obs",
        "sim_bridge" + "_predict",
        'mindie_agent.profiler.bench.bench_archetype' + "_subgraphs",
        ".bench_archetype" + "_subgraphs",
        "import bench_archetype" + "_subgraphs",
        "tools/" + "bench_packets",
        "tools." + "bench_packets",
    )
    offenders: list[tuple[str, str]] = []
    for folder in ("mindie_agent/profiler", "tests/profiler", "examples"):
        for py_file in sorted((repo_root / folder).rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            for token in retired_tokens:
                if token in text:
                    offenders.append((str(py_file.relative_to(repo_root)), token))
    assert offenders == [], f"retired module references remain: {offenders}"

    probe_code = (
        f"import json, sys; sys.path.insert(0, {str(repo_root)!r})\n"
        "import mindie_agent.profiler\n"
        "import mindie_agent.profiler.bench\n"
        "import mindie_agent.profiler.bench.campaign_runner\n"
        "import mindie_agent.profiler.bench.campaign_store\n"
        "import mindie_agent.profiler.bench.env_fingerprint\n"
        "import mindie_agent.profiler.bench.fabric_probe\n"
        "import mindie_agent.profiler.sim_export.sim_native_bridge\n"
        "leaked = sorted(m for m in ('torch', 'torch_npu', 'mindie_agent.sim') if m in sys.modules)\n"
        "print(json.dumps({'leaked': leaked}))\n"
    )
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-c", probe_code), cwd=repo_root, deadline=Deadline.from_timeout(10),
    ))
    assert proc.exit_code == 0, proc.stderr
    assert json.loads(proc.stdout)["leaked"] == []

    from mindie_agent.sim.observations import bench_packets

    case = _make_v2_case(acq="acq-pkt", shape={"tokens": 16, "width": 64}, split="train")
    plan = _make_v2_plan([case], plan_id="pkt-plan")
    fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    camp_dir = tmp_path / "pkt-camp"
    store = campaign_store.CampaignStore(camp_dir)
    committed = _store_cases(store, fp, plan, "run-pkt", 18.0)
    shard = Path(committed["shard_path"])
    bundle = bench_packets.build_packets(list(bench_packets.iter_receipts([shard])))
    assert bundle["manifest"]["observations"] >= 1


def test_fabric_probe_unified_campaign_runner_and_observation_v2(tmp_path, monkeypatch):
    from mindie_agent.profiler.bench import fabric_probe, operators_moe_comm, subgraph_runtime

    plan = fabric_probe.build_fabric_probe_plan(
        placement="a3_superpod_2x2",
        sizes=[4096],
        ops=["all_reduce", "all_to_all_v", "reduce_scatter"],
        warmup=1,
        iterations=2,
        timing_modes=["eager"],
    )
    bench_plan = fabric_probe.fabric_plan_to_bench_plan_v2(plan, sku="Ascend910_9392")
    assert bench_plan["schema"] == campaign_store.PLAN_V2_SCHEMA
    assert campaign_store.verify_seal(bench_plan, "plan_sha256") is True
    assert any(c["canonical_key"]["split_sizes"] for c in bench_plan["cases"])
    assert any(c["canonical_key"]["link_tiers"] == ["inter_node"] for c in bench_plan["cases"])
    assert any(c["canonical_key"]["link_tiers"] == ["intra_4p"] for c in bench_plan["cases"])

    # #2: Case-level group_ranks prevent undeclared cosets on a3_superpod_2x2
    specs = subgraph_runtime._explicit_group_specs(bench_plan["cases"])
    assert ("intra_package_sio.n0", (0, 1), False) in specs
    assert ("intra_package_sio.n1", (2, 3), False) in specs
    assert subgraph_runtime._cosets_for_ranks((0, 1), 4, spmd=False) == [[0, 1]]

    # #5: reduce_scatter encodes explicit input_bytes = size * group_size, output_bytes = size
    rs_case = next(c for c in bench_plan["cases"] if c["tier"] == "intra_package_sio.n0" and c["canonical_key"]["bench_builder"] == "reduce_scatter")
    assert rs_case["input_bytes"] == 8192 and rs_case["output_bytes"] == 4096
    [rank_zero] = [node for node in rs_case["nodes"] if node["kind"] == "collective"]
    assert rank_zero["input_bytes"] // 4 == 2048
    assert rank_zero["output_bytes"] // 4 == 1024

    hccs_plan = fabric_probe.build_fabric_probe_plan(
        placement="hccs_sw_2rail", sizes=[4096], ops=["send_recv"], warmup=0,
        iterations=1, timing_modes=["eager"],
    )
    hccs_v2 = fabric_probe.fabric_plan_to_bench_plan_v2(hccs_plan, sku="Ascend910_9392")
    sr_node = hccs_v2["cases"][0]["nodes"][0]
    assert sr_node["pairs"] == [[0, 1], [2, 3]]
    assert [operators_moe_comm._pair_for_rank(sr_node["pairs"], rank) for rank in range(4)] == [
        (0, 1), (0, 1), (2, 3), (2, 3),
    ]

    for style in ("uniform", "skew_circulant"):
        send, recv = zip(*(operators_moe_comm._circulant_splits(rank, 6, 1024, style)
                          for rank in range(6)), strict=True)
        for rank in range(6):
            assert recv[rank] == [send[src][rank] for src in range(6)]
            assert sum(send[rank]) == 1024

    # #6: single-host inter-node run with nnodes=2 + non-loopback addr is blocked when distinct nodes < 2
    cann_root = tmp_path / "cann"
    cann_root.mkdir()
    (cann_root / "ascend_toolkit_install.info").write_text("version=9.2\n", encoding="utf-8")
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend910_9392", soc_arch="A3", observed_clock_mhz=1650.0, clock_source="test",
        environ={}, cann_root=cann_root,
    )
    ok_single, reason_single = campaign_runner.verify_collective_topology(
        next(c for c in bench_plan["cases"] if c["canonical_key"]["link_tiers"] == ["inter_node"]),
        world_size=4, nnodes=2, master_addr="192.0.2.1", realized_node_ids=["h0", "h0", "h0", "h0"], require_node_evidence=True,
    )
    assert ok_single is False and reason_single == "inter_node_requires_multiple_distinct_nodes"
    ok_missing, reason_missing = campaign_runner.verify_collective_topology(
        next(c for c in bench_plan["cases"] if c["canonical_key"]["link_tiers"] == ["inter_node"]),
        world_size=4, nnodes=2, master_addr="192.0.2.1", realized_node_ids=None, require_node_evidence=True,
    )
    assert ok_missing is False and reason_missing == "inter_node_missing_realized_node_evidence"

    sio_plan = fabric_probe.build_fabric_probe_plan(
        placement="sio_pair", sizes=[4096, 65536], ops=["all_reduce"],
        warmup=0, iterations=2, timing_modes=["eager"],
    )
    sio_plan.update(physical_verification=True, topology_label="verified_sio", topology_source="explicit")
    sio_v2 = fabric_probe.fabric_plan_to_bench_plan_v2(sio_plan, sku="Ascend910_9392")
    normalized = campaign_runner.normalize_plan(sio_v2)
    compiled = campaign_runner._compile_campaign(normalized, "s1_joint", 2)
    assert all(item.timing.warmups == 0 and item.timing.repeats_per_trial == 2 for item in compiled.case_plans)
    assert all(item.timing.timing_modes == ("eager",) for item in compiled.case_plans)
    assert all(item.case_ranks == (0, 1) for item in compiled.case_plans)
    # Parse actual wire rows through the journal, fabric fitter and simulator packet importer.
    from mindie_agent.sim.observations import bench_packets

    store = campaign_store.CampaignStore(tmp_path / "fabric")
    rows = []
    for case in normalized["cases"]:
        for repeat, values in enumerate(((12.0, 14.0), (14.0, 16.0))):
            row = observation_row_v2(
                env_fingerprint_id=env_fp["env_fingerprint_id"],
                canonical_key_digest=case["canonical_key_digest"], acquisition_uid=case["acquisition_uid"],
                observed_clock_mhz=1650.0, clock_operator="elapsed_span", capture_mode="eager",
                plan_id=sio_v2["plan_id"], case={
                    **case, "hardware": "Ascend910_9392", "implementation": "hcclAllReduce",
                    "dtype": case["canonical_key"]["dtypes"]["input"], "layout": "ND",
                }, run_id="fabric-r1", boundary="device_kernel",
                timing_mode="eager", residency="warm_reuse", trial=0, repeat_index=repeat,
                rank=0, duration_ms=max(values) / 1000, source="capture://bench/fabric-fixture",
                validated=True, qualified=True, sku="Ascend910_9392", execution={"mode": "eager"},
                work_bytes=case["nodes"][0]["nbytes"],
            )
            row.update(rank_latencies_us={str(rank): value for rank, value in enumerate(values)},
                       timing_mode="eager", timer_source="device_event", group_size=2, group_ranks=[0, 1],
                       bytes=case["nodes"][0]["nbytes"], op="all_reduce", tier=case["tier"],
                       protocol=case["protocol"], cann_version=env_fp["cann_version"],
                       device_completion_us=max(values))
            rows.append(row)
    commit = store.commit_run(env_fp, run_id="fabric-r1", observation_rows=rows, case_entries=[])
    assert commit["record_count"] == len(rows) == 4
    shard = Path(commit["shard_path"])
    shard_rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines()]
    assert shard_rows == rows
    assert all(row["schema"] == "mindie-bench-observation/2" for row in shard_rows)
    assert {round(row["duration_ms"], 6) for row in shard_rows} == {0.014, 0.016}
    packet = bench_packets.build_packets(list(bench_packets.iter_receipts([shard])))
    assert packet["manifest"]["observations"] == len(rows)
    assert {round(sample["duration_ms"], 6) for part in packet["fit-rate"] for sample in part["samples"]} == {0.014, 0.016}
    parsed = fabric_probe.parse_fabric_probe_samples(shard)
    assert {row["rank"] for row in parsed} == {0, 1}
    assert {row["bytes"] for row in parsed} == {4096, 65536}
    assert len(parsed) == 8
    manifest = campaign_store.seal_payload({
        "schema": campaign_store.CAMPAIGN_SCHEMA,
        "run_shards": commit["run_shards"],
        "cases": [
            {"run_shard": commit["shard_relpath"], "event_ids": [row["sample_id"] for row in rows]},
        ],
    }, "campaign_sha256")
    manifest_path = shard.parent.parent / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert campaign_store.verify_seal(manifest, "campaign_sha256") is True
    assert fabric_probe.parse_fabric_probe_samples(manifest_path) == parsed
    assert {row["rank"]: row["group_size"] for row in parsed} == {0: 2, 1: 2}
    invalid_rows = [{**row, "qualified": False, "validated": False} for row in rows]
    failed_outcome = {
        "schema": "mindie-bench-observation/2", "record_type": "case_outcome",
        "status": "failed", "reason": "device_error", "case_id": "x", "rank": 0,
    }
    assert fabric_probe.fit_calibrated_fabric_profile(sio_plan, invalid_rows)["status"] != "calibrated"
    assert fabric_probe.fit_calibrated_fabric_profile(sio_plan, [failed_outcome])["status"] != "calibrated"
    assert fabric_probe.fit_calibrated_fabric_profile(
        sio_plan, [{**failed_outcome, "status": "unsupported"}],
    )["status"] != "calibrated"
    with pytest.raises(ProfilerUsageError, match="bench_run_shard_already_exists"):
        store.commit_run(env_fp, run_id="fabric-r1", observation_rows=rows, case_entries=[])
    assert store.load_index(env_fp["env_fingerprint_id"])["run_shards"] == commit["run_shards"]

    sio_phy = {**sio_plan, "allowed_phy_ids": [4, 5]}
    emitted = fabric_probe.emit_fabric_probe_script(sio_phy, sku="Ascend910_9392")
    assert emitted["syntax_ok"] is True
    assert "mindie-bench-observation/2" in emitted["script"]
    assert '"residency": "warm_reuse"' in emitted["script"]
    assert 'cli_argv.extend(["--allowed-phy-ids",' in emitted["script"]
    ns: dict = {"__name__": "fabric_script_campaign_test"}
    exec(compile(emitted["script"], "<fabric_script>", "exec"), ns)
    ident = ns["_sample_identity"]({"op": "all_reduce", "group_ranks": [0, 1], "protocol": "SIO"}, 4096, 0, "eager")
    assert ident["hardware"] == "Ascend910_9392" and ident["implementation"] == "hcclAllReduce"
    assert ns["PLAN"]["allowed_phy_ids"] == [4, 5]
    assert campaign_store.verify_seal(ns["BENCH_PLAN_V2"], "plan_sha256")
    dry_out = tmp_path / "fabric-dry.json"
    assert ns["main"](["--campaign-dir", str(tmp_path / "script-camp"), "--dry-run",
                       "--out", str(dry_out)]) == 0
    dry = json.loads(dry_out.read_text(encoding="utf-8"))
    assert dry["status"] == "dry_run"
    assert dry["world_size"] == 2 and dry["case_count"] == len(normalized["cases"])
    with pytest.raises(SystemExit) as exc:
        ns["main"](["--campaign-dir", str(tmp_path / "script-camp"), "--max-bytes", "4096", "--dry-run"])
    assert exc.value.code == 2

    # #13: bench subgraph --campaign-dir enforces rank_mismatch and --execution-mode eager
    v1_plan = {
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "plan_id": "v1-sub-test",
        "stage": "s0_local",
        "rank": 1,
        "world_size": 2,
        "execution_modes": ["eager", "aclgraph"],
        "cases": [{
            "case_id": "c-dec", "split": "train", "phase": "decode",
            "nodes": [{"node_id": "n0", "kind": "operator", "builder": "rms_norm", "dtype": "bf16", "shape": {"tokens": 8, "width": 64}}],
            "edges": [],
        }],
    }
    v1_path = tmp_path / "v1_sub.json"
    v1_path.write_text(json.dumps(campaign_store.seal_payload(v1_plan, "plan_sha256")),
                       encoding="utf-8")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    mismatch_out = tmp_path / "mismatch.json"
    with pytest.raises(ProfilerUsageError, match="bench_rank_world_or_node_mismatch"):
        campaign_runner.main_subgraph(["--plan", str(v1_path), "--campaign-dir", str(tmp_path / "sc"),
                                       "--dry-run", "--out", str(mismatch_out)])
    assert not mismatch_out.exists()
    monkeypatch.setenv("RANK", "1")
    eager_out = tmp_path / "eager_sub.json"
    assert campaign_runner.main_subgraph(["--plan", str(v1_path), "--campaign-dir", str(tmp_path / "sc"), "--execution-mode", "eager", "--dry-run", "--out", str(eager_out)]) == 0
    eager_payload = json.loads(eager_out.read_text(encoding="utf-8"))
    assert [c["capture_mode"] for c in eager_payload["cases"]] == ["eager"]


def test_two_rank_fabric_repeat_reduction_over_real_process_group(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    worker = """
import json
import sys

import torch
from mindie_agent.profiler.bench.campaign_runner import _reduce_collective_repeats
from mindie_agent.profiler.bench.subgraph_runtime import ControlChannel, TorchJointRuntime

rank, path = int(sys.argv[1]), sys.argv[2]
store = torch.distributed.FileStore(path, 2)
runtime = TorchJointRuntime(torch, rank=rank, world_size=2)
runtime.control = ControlChannel(store, rank, 5.0)
raw = [("eager", True, 0, index, 12.0 + 2 * (rank + index)) for index in (0, 1)]
result = _reduce_collective_repeats(
    raw, rank=rank, part_ranks=[0, 1], world_size=2, runtime=runtime, case_group=None,
)
print(json.dumps(result))
"""
    with ThreadPoolExecutor(max_workers=2) as pool:
        processes = [pool.submit(run_owned, ProcessSpec(
            argv=(sys.executable, "-c", worker, str(rank), str(tmp_path / "rendezvous")),
            deadline=Deadline.from_timeout(12),
        )) for rank in (0, 1)]
        results = [future.result() for future in processes]
    assert [result.exit_code for result in results] == [0, 0], [result.stderr for result in results]
    reduced = [json.loads(result.stdout) for result in results]
    assert reduced[0] == reduced[1]
    rows, rank_medians, incomplete = reduced[0]
    assert rows == [
        ["eager", True, 0, 0, 14.0, {"0": 12.0, "1": 14.0}],
        ["eager", True, 0, 1, 16.0, {"0": 14.0, "1": 16.0}],
    ]
    assert rank_medians == {"0": 13.0, "1": 15.0}
    assert incomplete is False


def test_probe_observed_clock_dual_die_a3_resolves_card_and_chip(tmp_path, monkeypatch) -> None:
    mapping_out = "\n".join(
        [
            "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name",
            "0       0        0              0            Ascend910",
            "0       1        1              1            Ascend910",
            "7       0        14             14           Ascend910",
            "7       1        15             15           Ascend910",
            "7       2        -              -            Mcu",
        ]
    )
    common_card7 = "\n".join(
        [
            "NPU ID : 7",
            "Chip Count : 2",
            "Chip ID : 0",
            "Aicore Freq(MHZ) : 1500",
            "Aicore curFreq(MHZ) : 1500",
            "Chip ID : 1",
            "Aicore Freq(MHZ) : 1650",
            "Aicore curFreq(MHZ) : 800",
        ]
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "npu-smi"
    common = tmp_path / "common.txt"
    call_log = tmp_path / "argv.jsonl"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\nfrom pathlib import Path\n"
        f"with Path({str(call_log)!r}).open('a') as log:\n"
        "    print(json.dumps(['npu-smi', *sys.argv[1:]]), file=log)\n"
        "if sys.argv[1:] == ['info', '-m']:\n"
        f"    print({mapping_out!r})\n"
        "elif sys.argv[1:] == ['info', '-t', 'common', '-i', '7']:\n"
        f"    print(Path({str(common)!r}).read_text())\n"
        "else:\n    sys.exit(2)\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    common.write_text(common_card7, encoding="utf-8")
    mhz, source = env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True)
    assert (mhz, source) == (800.0, "npu-smi_cur_freq_mhz")
    ok, reason = env_fingerprint.validate_clock_band(mhz, nominal_clock_mhz=1650.0)
    assert not ok and reason is not None and "clock_thermally_throttled" in reason
    assert [tuple(json.loads(line)) for line in call_log.read_text().splitlines()] == [
        ("npu-smi", "info", "-m"),
        ("npu-smi", "info", "-t", "common", "-i", "7"),
    ]
    # Missing curFreq on chip 1 must NOT fall back to nominal Aicore Freq or chip 0 curFreq.
    common_missing_cur = "\n".join(
        [
            "NPU ID : 7",
            "Chip Count : 2",
            "Chip ID : 0",
            "Aicore Freq(MHZ) : 1500",
            "Aicore curFreq(MHZ) : 1500",
            "Chip ID : 1",
            "Aicore Freq(MHZ) : 1650",
        ]
    )
    common.write_text(common_missing_cur, encoding="utf-8")
    assert env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True) == (None, "unavailable")
    # Idle DVFS P-state (Usage Rate == 0%, curFreq 800, configured Freq 1650) reports configured 1650 MHz,
    # whereas loaded throttling (Usage Rate > 0%, curFreq 800) still reports 800 MHz and fails band check.
    common_idle_dvfs = "\n".join(
        [
            "NPU ID : 7",
            "Chip Count : 2",
            "Chip ID : 0",
            "Aicore Usage Rate(%) : 0",
            "Aicore Freq(MHZ) : 1650",
            "Aicore curFreq(MHZ) : 800",
            "Chip ID : 1",
            "Aicore Usage Rate(%) : 0",
            "Aicore Freq(MHZ) : 1650",
            "Aicore curFreq(MHZ) : 800",
        ]
    )
    common.write_text(common_idle_dvfs, encoding="utf-8")
    assert env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True) == (1650.0, "configured_freq_fallback")
    common_loaded_throttled = common_idle_dvfs.replace("Chip ID : 1\nAicore Usage Rate(%) : 0", "Chip ID : 1\nAicore Usage Rate(%) : 85")
    common.write_text(common_loaded_throttled, encoding="utf-8")
    assert env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True) == (800.0, "npu-smi_cur_freq_mhz")
    assert "allow_npu_smi=not bool(args.allow_cpu_smoke)" in Path(campaign_runner.__file__).read_text(encoding="utf-8")


