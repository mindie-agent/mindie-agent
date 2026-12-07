# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for profiler measurement and export parity."""

from __future__ import annotations

import hashlib
import json
from io import StringIO
from pathlib import Path
from shutil import copyfile

import pytest
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.sim_structure_ingress import _case_hardware_peaks
from mindie_agent.profiler.bench.env_fingerprint import infer_soc_arch
from mindie_agent.profiler.bench.fabric_probe import (
    build_fabric_probe_plan,
    emit_fabric_probe_script,
    fit_calibrated_fabric_profile,
    parse_fabric_probe_samples,
)
from mindie_agent.profiler.cli.main import run_cli
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import (
    _bundle_from_dir,
    export_native_observations,
    export_sim_case,
)
from mindie_agent.profiler.sim_export.sim_bridge_observed import _observed_from_report
from mindie_agent.profiler.sources import _dfx_trace, atomic_io
from mindie_agent.profiler.sources.events import ProfilerUsageError

pytestmark = pytest.mark.tier1

_FIXTURES = Path(__file__).parent / "fixtures"
_KERNEL_CSV = _FIXTURES / "r64_sfa_service" / "kernel_details.csv"


def test_inventory_schema_and_atomic_artifact(tmp_path):
    output = StringIO()
    assert run_cli(["inventory", "--schema"], stdout=output) == 0
    assert json.loads(output.getvalue())["command"] == "mindie profiler inventory"
    path = tmp_path / "artifact.json"
    assert atomic_io.safe_write_bytes(path, b"{}\n")
    assert path.read_bytes() == b"{}\n"


def test_a5_hardware_alias_and_dcp_stage_geometry():
    assert infer_soc_arch("Ascend910_9599") == infer_soc_arch("Ascend950DT_9582") == "A5"
    device = {"rates": {"hbm": 1e12, "bf16": 1e14}}
    case = {"machine": {"devices": [device] * 4}, "runtime": {"parallel": {"tp": 4, "cp": 2, "pcp": 1, "pp": 1, "dp": 1}}}
    assert _case_hardware_peaks(case)["hbm_peak_bytes_per_s"] == 1e12


def test_child_dfx_uses_core_redaction():
    _dfx_trace.reset(active=True)
    secret = "10." + "24.7.19"
    _dfx_trace.record_lock_wait(f"/srv/captures/{secret}/.campaign.lock", 1.0)
    _dfx_trace.record_degraded("timeout", f"failed on {secret}")
    _dfx_trace.record_integrity(dropped_reasons=[f"read error on {secret}"])
    output = StringIO()
    sentinel = _dfx_trace.emit_sentinel(output)
    error = _dfx_trace.emit_child_error(RuntimeError(f"failed on {secret}"), stream=output)
    for line in (sentinel, error):
        assert secret not in line
        assert "[REDACTED:PRIVATE_IP]" in line


def test_rank_scope_and_native_occurrence_identity(tmp_path):
    for rank in (0, 1):
        directory = tmp_path / f"rank_{rank}"
        directory.mkdir()
        copyfile(_KERNEL_CSV, directory / _KERNEL_CSV.name)
    rank0 = analyze_profile(tmp_path, ranks=["0"], source="csv", full_range=True)
    (tmp_path / "summary.json").write_text(json.dumps(rank0), encoding="utf-8")
    selected = _bundle_from_dir(tmp_path, rank=1)
    assert selected["selected_rank"] == "rank_1"
    assert selected["report"] is None
    assert selected["csv"]["kernel_details.csv"].parent.name == "rank_1"
    report = analyze_profile(tmp_path, ranks=["1"], source="csv", full_range=True)
    assert {row["rank_id"] for row in report["window_accounting"]} == {"rank_1"}
    assert report["source_identity"]["sources"][0]["path"].endswith("rank_1/kernel_details.csv")
    native = export_native_observations(tmp_path, rank="1")
    events = {row["occurrence"]["event_id"] for row in native["observations"]}
    assert {row["occurrence"]["rank"] for row in native["observations"]} == {"rank_1"}
    hotspot = report["top_hotspot_kernels"][0]
    assert set(hotspot["evidence_locator"]["event_ids"]) <= events
    automatic = export_native_observations(_KERNEL_CSV.parent, max_events=1)
    assert automatic["observations"][0]["occurrence"]["rank"] == _KERNEL_CSV.parent.name


def test_raw_csv_and_c7_preserve_variants_and_average():
    bundle = _bundle_from_dir(_KERNEL_CSV.parent)
    raw_operators = bundle["source_observed"]["top_operators"]
    assert raw_operators
    for operator in raw_operators:
        assert operator["avg_time_ms"] == pytest.approx(operator["total_time_ms"] / operator["count"])
    report = analyze_profile(_KERNEL_CSV.parent, source="csv", full_range=True)
    operators = _observed_from_report(report)["top_operators"]
    rows = report["top_hotspot_kernels"][:10]
    assert any(row["input_shapes"] for row in rows)
    for operator, row in zip(operators, rows, strict=True):
        assert operator["input_shapes"] == row["input_shapes"]
        assert operator["input_dtypes"] == row["input_dtypes"]
        assert operator["p50_ms"] == row["measured_device_ms_p50"]
        assert operator["avg_time_ms"] == pytest.approx(row["measured_device_ms_total"] / row["call_count"])


def test_request_batch_override_preserves_request_fields():
    first = {"request_id": "a", "arrival_ms": 0.0, "prompt_tokens": 512, "output_tokens": 8,
             "priority": 5, "prefix_cache_key": "shared-a", "prefix_tokens": 128,
             "text_prompt_tokens": 480, "media_tokens": 32, "media_encoded": True,
             "chain_id": 7, "gap_ms": 15.0}
    source = {"run_meta": {"model_name": "deepseek-v3.2", "hardware": "a3",
                           "workload": {"phase": "decode", "requests": [first, {**first, "request_id": "b"}]}}}
    runtime = {"max_num_seqs": 8, "max_num_batched_tokens": 4096,
               "max_model_len": 8192, "kv_block_size": 128, "enable_chunked_prefill": True}
    with use_sim_export_services(_sim_export_services()):
        case = export_sim_case(
            source, batch_size=1, graph_mode="eager", tp=1, dp=1, ep=1, pp=1, cp=1, pcp=1,
            runtime_overrides=runtime,
        )
    assert case["workload"]["requests"] == [first]


def test_checkpoint_repo_resolves_through_sim_compose(tmp_path):
    source = tmp_path / "cmd.sh"
    source.write_text("vllm serve Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot --enforce-eager --max-model-len 4096\n", encoding="utf-8")
    with use_sim_export_services(_sim_export_services()):
        case = export_sim_case(
            source, chip="a3", batch_size=1, seq_len=256, decode_steps=4, prefix_len=0, phase="decode",
        )
    assert case["model"]["name"].lower() == "deepseek-v3.2"


def test_emitted_script_uses_warm_identity_and_bundled_runner(tmp_path):
    plan = build_fabric_probe_plan(placement="sio_pair", sizes=[4096], ops=["all_reduce"], duration_s=30)
    script = emit_fabric_probe_script(plan, sku="a3")["script"]
    namespace = {"__name__": "fabric_script_test"}
    exec(compile(script, "<fabric_script>", "exec"), namespace)
    cold = namespace["BENCH_PLAN_V2"]["cases"][0]
    warm_meta = namespace["_warm_case_meta"](namespace["BENCH_PLAN_V2"])
    warm_id, acquisition = next(iter(warm_meta.values()))
    assert acquisition == cold["acquisition_uid"]
    assert warm_id.startswith("fabric-warm-")
    assert cold["canonical_key_digest"] not in warm_id
    assert namespace["main"](["--campaign-dir", str(tmp_path), "--dry-run"]) == 0


def _fabric_row(rank, size, **fields):
    return {"schema": "mindie-bench-observation/2", "tier": "inter_node_roce", "op": "all_reduce",
            "bytes": size, "rank": rank, "group_ranks": [0, 1], "group_size": 2,
            "latency_us": 2 + size / 4096, "device_completion_us": 2 + size / 4096,
            "timing_mode": "eager", "timer_source": "device_event", "protocol": "RoCE", "run_id": "probe-run", "validated": True,
            "qualified": True, **fields}


def _fabric_plan(ranks):
    return {"physical_verification": True, "topology_label": "declared",
            "tiers": [{"tier": "inter_node_roce", "ranks": ranks, "protocol": "RoCE"}]}


def test_fabric_fit_requires_runtime_placement_and_separates_residency():
    plan = _fabric_plan([0, 1])
    samples = [_fabric_row(rank, size, residency=residency, realized_host_id="same-host",
                           multi_node_rendezvous=True, repeat_index=0)
               for rank in (0, 1) for size in (4096, 8192) for residency in ("cold_hbm", "warm_reuse")]
    unverified = fit_calibrated_fabric_profile(plan, samples)
    assert not unverified["topology_verified"]
    assert not unverified["usable_for_link_override"]
    for row in samples:
        row["realized_host_id"] = f"node-{row['rank']}"
    verified = fit_calibrated_fabric_profile(plan, samples)
    assert verified["topology_verified"]
    assert verified["usable_for_link_override"]
    conditions = verified["tiers"]["inter_node_roce"]["operations"]["all_reduce"]["conditions"]
    assert {item["residency"]: item["sample_count"] for item in conditions} == {"cold_hbm": 2, "warm_reuse": 2}


def test_rotating_pair_fit_uses_each_round_and_rejects_idle_ranks():
    plan = _fabric_plan([0, 1, 2, 3])
    plan["tiers"][0]["pairs"] = [[0, 2], [1, 3]]
    samples = [_fabric_row(rank, size, op="send_recv", pair=pair, group_ranks=pair,
                           repeat_index=0, round_index=round_index)
               for round_index, pair in enumerate(([0, 2], [0, 3]))
               for rank in pair for size in (4096, 8192)]
    samples.append(_fabric_row(1, 4096, op="send_recv", group_ranks=[0, 1, 2, 3], group_size=4,
                               repeat_index=0))
    fit = fit_calibrated_fabric_profile(plan, samples)
    condition = fit["tiers"]["inter_node_roce"]["operations"]["send_recv"]["conditions"][0]
    assert condition["sample_count"] == 4
    assert [row["reason"] for row in fit["rejected_samples"]] == ["send_recv_pair_unverified"]


def test_manifest_uses_each_shard_repeat(tmp_path):
    rows = [_fabric_row(0, 4096, sample_id=f"sample-{index}", repeat_index=index,
                        latency_us=max(pair), device_completion_us=max(pair),
                        rank_latencies_us=dict(zip(("0", "1"), pair, strict=True)))
            for index, pair in enumerate(((30, 10), (10, 30), (10, 10)))]
    shard = tmp_path / "runs" / "run.jsonl"
    shard.parent.mkdir()
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    shard.write_bytes(data)
    relative = shard.relative_to(tmp_path).as_posix()
    manifest = {"schema": "mindie-bench-campaign/1",
                "run_shards": [{"path": relative, "observations_sha256": hashlib.sha256(data).hexdigest()}],
                "cases": [{"run_shard": relative, "event_ids": [row["sample_id"] for row in rows],
                           "rank_latencies_us": {"0": 10, "1": 10}}]}
    path = tmp_path / "campaign_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert parse_fabric_probe_samples(path) == parse_fabric_probe_samples(shard)
    assert {row["repeat_index"] for row in parse_fabric_probe_samples(path)} == {0, 1, 2}
    fit = fit_calibrated_fabric_profile(_fabric_plan([0, 1]), path)
    condition = fit["tiers"]["inter_node_roce"]["operations"]["all_reduce"]["conditions"][0]
    assert condition["raw"]["4096"]["p50_us"] == 30
    with pytest.raises(ProfilerUsageError, match="manifest path"):
        parse_fabric_probe_samples(manifest)
