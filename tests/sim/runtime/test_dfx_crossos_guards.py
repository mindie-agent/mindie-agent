# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0/1 regression guards for mindie_sim Seam S1 DFX, Cross-OS, _data, ijson, and calibration."""
from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_SIM = REPO_ROOT / "mindie_agent" / "sim"


def _parse_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level
            mod = node.module or ""
            found.add(f"{prefix}{mod}")
            for alias in node.names:
                if mod:
                    found.add(f"{prefix}{mod}.{alias.name}")
                else:
                    found.add(f"{prefix}{alias.name}")
    return found


# ---------------------------------------------------------------------------
# 1. Seam S1: dfx_trace.py, __main__.py AG016 compliance, cli/__init__.py
# ---------------------------------------------------------------------------


def test_dfx_trace_line_budget_header_stdlib_and_ag016():
    trace_path = SRC_SIM / "dfx_trace.py"
    text = trace_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 120, f"dfx_trace.py exceeded 120 lines: {len(lines)}"
    assert "Copyright (c) Huawei Technologies Co., Ltd. 2026-2026." in text
    assert "Mulan PSL v2" in text
    assert "StreamHandler" not in text

    imports = _parse_imports(trace_path)
    assert not any(m.startswith(("mindie_agent", "mindie_profiler")) for m in imports)

    # AG016: dfx_trace MUST NOT be imported from subpackages such as cli/ or public/
    for subpkg in ("cli", "public"):
        for py in (SRC_SIM / subpkg).rglob("*.py"):
            assert "dfx_trace" not in py.read_text(encoding="utf-8"), f"AG016 violation in {py}"
    assert "dfx_trace" in (SRC_SIM / "__main__.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("env_var", ["MINDIE_DFX_TRACE", "MINDIE_DFX_TRACE_PROTOCOL"])
def test_dfx_trace_env_activation_size_cap_and_roundtrip(monkeypatch, env_var):
    from mindie_agent.core.dfx_trace import parse_dfx_trace_sentinel
    from mindie_agent.sim import dfx_trace

    monkeypatch.delenv("MINDIE_DFX_TRACE", raising=False)
    monkeypatch.delenv("MINDIE_DFX_TRACE_PROTOCOL", raising=False)
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-sim-s1-99")
    dfx_trace.reset()

    inactive = io.StringIO()
    assert dfx_trace.emit_sentinel(stream=inactive, command="report", exit_code=0) is None
    assert inactive.getvalue() == ""

    monkeypatch.setenv(env_var, "1")
    dfx_trace.reset()
    dfx_trace.record_phase("ingress", 1.5)
    dfx_trace.record_phase("schedule", 4.25)
    dfx_trace.record_degraded("fallback_op", "op_x")
    dfx_trace.record_provenance(
        calibration_source="primitive_table",
        calibrated_ops_ratio=0.95,
        fallback_ops=["op_a", "op_b"],
        backend_used="c11",
    )

    buf = io.StringIO()
    raw = dfx_trace.emit_sentinel(stream=buf, command="report", exit_code=0)
    assert raw is not None
    assert raw.startswith("__MINDIE_DFX_TRACE__ {")
    assert raw.endswith("\n") and raw.count("\n") == 1
    assert raw.isascii()
    assert len(raw.encode("ascii")) <= 2048

    parsed = parse_dfx_trace_sentinel(raw)
    assert parsed is not None
    assert parsed["schema"] == "mindie-dfx-child/1"
    assert parsed["component"] == "mindie_sim"
    assert parsed["op_id"] == "op-sim-s1-99"
    assert parsed["degraded"] is True
    assert parsed["degraded_reasons"] == ["fallback_op:op_x"]
    assert parsed["phase_timings_ms"]["ingress"] == 1.5
    assert parsed["sim_provenance"]["backend_used"] == "c11"

    # Stress byte cap <= 2,048 B
    for idx in range(200):
        dfx_trace.record_degraded(f"code_{idx}", "d" * 100)
    dfx_trace.record_provenance(fallback_ops=[f"fallback_kernel_{i}_" + "x" * 40 for i in range(60)])
    big_buf = io.StringIO()
    big_raw = dfx_trace.emit_sentinel(stream=big_buf, command="report", exit_code=0)
    assert big_raw is not None and big_raw.isascii()
    assert len(big_raw.encode("ascii")) <= 2048
    assert parse_dfx_trace_sentinel(big_raw) is not None

    err_buf = io.StringIO()
    dfx_trace.emit_child_error(RuntimeError("sim boom"), exit_code=1, stream=err_buf)
    err_doc = json.loads(err_buf.getvalue().strip())
    assert err_doc["schema"] == "mindie-child-error/1"
    assert err_doc["component"] == "mindie_sim"
    assert err_doc["op_id"] == "op-sim-s1-99"
    assert err_doc["exit_code"] == 1


def test_main_wraps_dfx_scope_and_cli_exit_code_split(monkeypatch, capsys):
    import mindie_agent.sim.__main__ as sim_main
    import mindie_agent.sim.cli as sim_cli
    from mindie_agent.core.dfx_trace import parse_dfx_trace_sentinel

    monkeypatch.setenv("MINDIE_DFX_TRACE", "1")
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-cli-split")

    # 1. OSError -> exit 1 with mindie-child-error/1
    monkeypatch.setattr(sim_cli, "run", lambda _args: (_ for _ in ()).throw(OSError("disk full")))
    rc_os = sim_main.main(["inspect", "missing.json"])
    assert rc_os == 1
    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    child_err = next(json.loads(ln) for ln in err_lines if ln.startswith("{"))
    assert child_err["schema"] == "mindie-child-error/1"
    assert child_err["exit_code"] == 1
    sentinel = parse_dfx_trace_sentinel("\n".join(err_lines))
    assert sentinel is not None and sentinel["exit_code"] == 1 and sentinel["op_id"] == "op-cli-split"

    # 2. CliUsageError -> exit 2 with mindie-child-error/1
    monkeypatch.setattr(
        sim_cli, "run", lambda _args: (_ for _ in ()).throw(sim_cli.CliUsageError("bad flag")),
    )
    rc_usage = sim_main.main(["inspect", "missing.json"])
    assert rc_usage == 2
    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    child_err = next(json.loads(ln) for ln in err_lines if ln.startswith("{"))
    assert child_err["schema"] == "mindie-child-error/1"
    assert child_err["exit_code"] == 2

    # 3. TimeoutError propagates (never swallowed by except OSError)
    monkeypatch.setattr(sim_cli, "run", lambda _args: (_ for _ in ()).throw(TimeoutError("deadline")))
    with pytest.raises(TimeoutError, match="deadline"):
        sim_main.main(["inspect", "missing.json"])
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 2. _data/{abi,primitives} loaders + TimeoutError before OSError
# ---------------------------------------------------------------------------


def test_packaged_data_loaders_and_timeout_propagation(monkeypatch):
    from mindie_agent.sim.backends import abi_registry
    from mindie_agent.sim.primitives import loader

    prim_dir = loader.default_primitives_dir()
    abi_dir = abi_registry.default_abi_dir()
    assert prim_dir == (SRC_SIM / "_data" / "primitives").resolve()
    assert (prim_dir / "manifest.json").is_file()
    assert abi_dir == (SRC_SIM / "_data" / "abi").resolve()
    assert (abi_dir / "abi_schema_manifest.json").is_file()
    manifest = loader.load_manifest()
    assert manifest["tables"]

    # Ensure TimeoutError propagates out of default_abi_dir / default_primitives_dir
    orig_is_file = Path.is_file

    def _no_packaged(self: Path) -> bool:
        if "_data" in self.parts:
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _no_packaged)
    monkeypatch.setattr(
        abi_registry.importlib.resources,
        "files",
        lambda _pkg: (_ for _ in ()).throw(TimeoutError("fs_timeout")),
    )
    with pytest.raises(TimeoutError, match="fs_timeout"):
        abi_registry.default_abi_dir()


# ---------------------------------------------------------------------------
# 3. Cache isolation (ascend.py) + binary GiB & gen counter (custom_hardware.py)
# ---------------------------------------------------------------------------


def test_ascend_profiles_copy_isolation_and_custom_hardware_gib_and_gen():
    from mindie_agent.sim import custom_hardware
    from mindie_agent.sim.backends.ascend import profiles as load_ascend_profiles

    p1 = load_ascend_profiles()
    first_sku = next(iter(p1))
    orig_arch = p1[first_sku]["architecture"]
    p1[first_sku]["architecture"] = "CORRUPTED"
    p1["__injected__"] = {"bad": True}

    p2 = load_ascend_profiles()
    assert p2[first_sku]["architecture"] == orig_arch
    assert "__injected__" not in p2

    # Binary GiB (1024**3) instead of decimal 1e9
    machine = custom_hardware.build_custom_hardware_machine({"hbm_gb": 144.0}, num_devices=1)
    assert machine["device"]["memory_bytes"] == 144 * (1024 ** 3)
    assert machine["device"]["memory_bytes"] != int(144.0 * 1e9)

    # Monotonic thread-safe generation counter
    g0 = custom_hardware.get_custom_sku_generation()
    sku_name = "Test_DFX_Gen_SKU_01"
    try:
        custom_hardware.register_custom_hardware_sku(sku_name, {"hbm_gb": 64.0})
        g1 = custom_hardware.get_custom_sku_generation()
        assert g1 == g0 + 1

        def _worker(idx: int) -> None:
            custom_hardware.register_custom_hardware_sku(f"Test_DFX_Gen_Thr_{idx}", {"hbm_gb": 64.0})

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert custom_hardware.get_custom_sku_generation() >= g1 + 4
    finally:
        custom_hardware.unregister_custom_hardware_sku(sku_name)
        for i in range(4):
            custom_hardware.unregister_custom_hardware_sku(f"Test_DFX_Gen_Thr_{i}")


# ---------------------------------------------------------------------------
# 4. Win11 CREATE_NO_WINDOW, sweep timeout hygiene, and PD report codec role
# ---------------------------------------------------------------------------


def test_win11_create_no_window_in_runtime_advisor_and_sweep_stage(monkeypatch):
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.sweep import stage

    captured_run: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        captured_run.update(kwargs)
        return SimpleNamespace(returncode=0, stdout=str(16 * 1024 ** 3))

    monkeypatch.setattr(runtime_advisor.os, "name", "nt")
    monkeypatch.setattr(runtime_advisor.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(runtime_advisor.subprocess, "run", _fake_run)
    assert runtime_advisor._darwin_memory_gib() == (16.0, 8.0)
    assert captured_run.get("creationflags") == 0x08000000

    # sweep/stage.py Popen CREATE_NO_WINDOW + bounded post-kill communicate(timeout=...)
    captured_popen: dict[str, object] = {}
    communicate_calls: list[dict[str, object]] = []

    class _FakeProc:
        returncode = -9

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, input=None, timeout=None):
            communicate_calls.append({"has_input": input is not None, "timeout": timeout})
            if len(communicate_calls) == 1:
                raise subprocess.TimeoutExpired(cmd=["python"], timeout=0.01)
            return b"", b""

        def kill(self):
            captured_popen["killed"] = True

    def _fake_popen(cmd, **kwargs):
        captured_popen.update(kwargs)
        return _FakeProc()

    monkeypatch.setattr(stage.os, "name", "nt")
    monkeypatch.setattr(stage.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(stage.subprocess, "Popen", _fake_popen)
    with pytest.raises(TimeoutError, match="candidate_timeout"):
        stage.evaluate_sweep_job({"dummy": 1}, stage.STAGE_SCREEN, budget_s=0.5)
    assert captured_popen.get("creationflags") == 0x08000000
    assert captured_popen.get("killed") is True
    assert len(communicate_calls) == 2
    assert communicate_calls[1]["timeout"] is not None and float(communicate_calls[1]["timeout"]) > 0


def test_cli_report_pd_bundle_facts_never_emit_fake_deployment_mode_flag():
    from mindie_agent.sim.cli.report import _bundle_facts_for_codec
    from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec

    mem = SimpleNamespace(
        dp=1, tp=4, ep=1, pp=1, dcp=1, pcp=1, concurrency=16,
        weight_quant="BF16", cache_dtype="bf16", fits_hbm=True, max_stage_hbm_bytes=1e9,
    )
    bundle = SimpleNamespace(
        model_name="qwen3-32b", hardware_sku="Ascend910_9362", phase="decode",
        prompt_tokens=1024, output_tokens=128, spec_proposals=0, spec_method=None,
        step_span_us=5000.0, memory_ledger=mem,
        effective_config={"arch_family": "a3", "has_mla": False},
    )
    facts = _bundle_facts_for_codec(bundle, role="pd_disaggregated")
    assert facts["role"] == "pd_decode"
    script = VllmAscendLaunchCodec().render_launch_config(facts)
    assert "--deployment-mode pd_disaggregated" not in script
    assert "--kv-transfer-config" in script


# ---------------------------------------------------------------------------
# 5. Lazy ijson fallbacks (commands.py, calibration.py, captures.py)
# ---------------------------------------------------------------------------


def test_ijson_absent_fallbacks(monkeypatch, tmp_path):
    from mindie_agent.sim.cli import commands
    from mindie_agent.sim.observations import captures

    monkeypatch.setitem(sys.modules, "ijson", None)

    # 1. cli/commands.py streaming JSON decoder fallback
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"a": 1}\n{\n  "b": 2\n}\n{"c": [3, 4]}\n', encoding="utf-8")
    assert list(commands._iter_json_values_stream(samples)) == [{"a": 1}, {"b": 2}, {"c": [3, 4]}]

    # 3. observations/captures.py zero top-level import ijson & stdlib JSON fallback
    cap_tree = ast.parse((SRC_SIM / "observations" / "captures.py").read_text(encoding="utf-8"))
    for stmt in cap_tree.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.FunctionDef):
                break
            if isinstance(node, ast.Import) and any(a.name == "ijson" for a in node.names):
                pytest.fail("captures.py must not eagerly import ijson at module top level")
    doc = tmp_path / "obs.json"
    doc.write_text(json.dumps({"items": [{"x": 1}, {"x": 2}], "tag": "ok"}), encoding="utf-8")
    assert list(captures.json_items(doc, "items.item")) == [{"x": 1}, {"x": 2}]
    assert captures.json_top_fields(doc, {"tag"}) == {"tag": "ok"}


# ---------------------------------------------------------------------------
# 6. Zero mindie_profiler imports, pure-stdlib kernel_rows, A-CAL-02, A-CAL-03,
#    onboarding contracts/operator/sku guards, and subgraph_parity JSON errors
# ---------------------------------------------------------------------------


def test_zero_mindie_profiler_imports_and_stdlib_kernel_rows(monkeypatch, tmp_path):
    for rel in ("observations/captures.py", "onboarding/profiler_normalizer.py"):
        imports = _parse_imports(SRC_SIM / rel)
        bad = [m for m in imports if "mindie_profiler" in m or "mindie_agent" in m]
        assert not bad, f"Forbidden cross-package imports in {rel}: {bad}"

    monkeypatch.setitem(sys.modules, "mindie_profiler", None)
    monkeypatch.setitem(sys.modules, 'mindie_agent.profiler.sources.normalized', None)
    from mindie_agent.sim.observations.captures import kernel_rows, profiler_rows

    csv_text = (
        "Name,Type,Accelerator Core,Task Start Time(us),Duration(us),Block Dim,"
        "Stream ID,Device_id,Input Shapes,Input Data Types,Input Formats,"
        "Output Shapes,Output Data Types,Output Formats,aic_mac_time(us)\n"
        'MatMulV2,MatMul,AI_CORE,100.5,12.25,24,3,0,"16,32;32,64",BF16;BF16,ND;ND,"16,64",BF16,ND,10.0\n'
        'StepMarker,Event,CPU,120.0,0.0,0,3,0,"","","","", "", "",\n'
    )
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    gz_path = tmp_path / "kernel_details.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
        gz.write(csv_text)

    rows = list(kernel_rows(csv_path))
    assert len(rows) == 1
    assert rows[0].name == "MatMulV2"
    assert rows[0].start_ns == 100500
    assert rows[0].duration_ns == 12250
    assert rows[0].blocks == 24
    assert rows[0].input_shapes == ((16, 32), (32, 64))
    assert rows[0].counters_us == {"aic_mac_time(us)": 10.0}
    assert rows[0].event.device_id == "0"

    all_rows = list(kernel_rows(gz_path, include_zero_duration=True))
    assert len(all_rows) == 2 and all_rows[1].name == "StepMarker"
    proj = list(profiler_rows(csv_path))
    assert len(proj) == 1 and proj[0]["kernel"] == "MatMulV2"


def test_acal02_bucket_shard_path_and_json_only_builder_resolver(tmp_path):
    from mindie_agent.sim.onboarding import profiler_normalizer as pn
    from mindie_agent.sim.schema.bench_matrix import (
        BenchEnvFingerprint,
        CampaignManifest,
        RunShardDescriptor,
        compute_campaign_sha256,
    )

    # A-CAL-02: buckets/<env_fingerprint_id>/runs/<run_id>.jsonl
    env_fp = BenchEnvFingerprint(
        sku="Ascend910_9362",
        soc_arch="A3",
        hw_geometry={"aic_count": 20, "aiv_count": 40, "l2_bytes": 192 * 1024 ** 2, "hbm_bytes": 64 * 1024 ** 3},
        driver_version="24.1.0",
        cann_version="9.3.0",
        cann_innerversion="V100R001C21SPC001",
        cann_packages={"runtime": "9.3.0"},
        torch_version="2.5.1",
        torch_npu_version="2.5.1",
        va_commit="abcdef012345",
        triton_version="absent",
        custom_op_libs={},
        profiler_version="0.2.0",
        timing_protocol_id="cold_ring_v1",
    )
    env_id = env_fp.env_fingerprint_id
    cdir = tmp_path / "campaign"
    bdir = cdir / "buckets" / env_id
    runs_dir = bdir / "runs"
    runs_dir.mkdir(parents=True)
    obs_line = json.dumps({"schema": "mindie-bench-observation/2", "case_id": "c1", "p50_us": 12.5}) + "\n"
    shard_bytes = obs_line.encode("utf-8")
    (runs_dir / "run_001.jsonl").write_bytes(shard_bytes)
    (bdir / "observations.jsonl").write_bytes(shard_bytes)
    shard_sha = hashlib.sha256(shard_bytes).hexdigest()

    camp = CampaignManifest(
        campaign_id="camp-a-cal-02",
        env_fingerprint_id=env_id,
        plan_id="plan-1",
        plan_sha256="a" * 64,
        version_fingerprint=env_fp,
        clock_operator="busy_union",
        observations_jsonl="observations.jsonl",
        observations_sha256=shard_sha,
        cases=(),
        run_shards=(RunShardDescriptor("run_001", "runs/run_001.jsonl", shard_sha, 1),),
    )
    doc = camp.to_dict()
    doc["campaign_sha256"] = compute_campaign_sha256(doc)
    (cdir / "campaign_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    collected = pn._collect_rank_outputs(tmp_path, tmp_path / "missing_out.json", tmp_path / "missing_obs.jsonl", 1, cdir=cdir)
    assert len(collected) >= 1 and collected[0]["case_id"] == "c1"

    # Also verify flat manifest fallback when buckets/<env_id> does not exist
    flat_dir = tmp_path / "flat_campaign"
    (flat_dir / "runs").mkdir(parents=True)
    (flat_dir / "runs" / "run_001.jsonl").write_bytes(shard_bytes)
    (flat_dir / "observations.jsonl").write_bytes(shard_bytes)
    (flat_dir / "campaign_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    flat_collected = pn._collect_rank_outputs(tmp_path, tmp_path / "missing_out.json", tmp_path / "missing_obs.jsonl", 1, cdir=flat_dir)
    assert len(flat_collected) >= 1 and flat_collected[0]["case_id"] == "c1"

    # JSON-only resolve_profiler_builder_strict (zero mindie_profiler import, zero sys.modules mutation)
    before_mods = set(sys.modules)
    builder, abi = pn.resolve_profiler_builder_strict(
        "norm", "rms_norm", "aclnnRmsNorm", profiler_root=REPO_ROOT,
    )
    assert builder and abi
    assert 'mindie_agent.profiler.bench.operators' not in (set(sys.modules) - before_mods)


def test_acal03_calibrated_fabric_profile_consumer(tmp_path):
    from mindie_agent.sim.observations.bench_packets import (
        CALIBRATED_FABRIC_PROFILE_SCHEMA,
        PacketError,
        load_calibrated_fabric_profile,
    )

    payload = {
        "schema": CALIBRATED_FABRIC_PROFILE_SCHEMA,
        "status": "calibrated",
        "sku": "Ascend910_9362",
        "env_fingerprint_id": "env-a3-cann93-1234",
        "world_size": 8,
        "ranks_per_node": 8,
        "topology": "a3_hccs",
        "topology_label": "hccs_8p",
        "topology_verified": True,
        "usable_for_link_override": True,
        "missing_tiers": [],
        "tiers": {
            "intra_node": {
                "operations": {
                    "all_reduce": {
                        "alpha_us": 6.5,
                        "beta_ns_per_byte": 0.005,
                        "bandwidth_gbps": 200.0,
                        "se_alpha_us": 0.2,
                        "se_beta_ns_per_byte": 0.0001,
                        "congestion_factor": 1.05,
                        "holdout_mape_pct": 2.3,
                        "fit_quality": "good",
                        "qualified": True,
                        "sample_count": 40,
                        "size_count": 5,
                        "primary_timing_mode": "eager",
                    }
                }
            }
        },
    }
    p = tmp_path / "hccl_profile.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_calibrated_fabric_profile(p, expected_sku="Ascend910_9362", require_usable=True)
    assert loaded["sku"] == "Ascend910_9362"
    assert loaded["env_fingerprint_id"] == "env-a3-cann93-1234"
    assert loaded["tiers"]["intra_node"]["all_reduce"]["bandwidth_gbps"] == pytest.approx(200.0)

    with pytest.raises(PacketError, match="calibrated_fabric_sku_mismatch"):
        load_calibrated_fabric_profile(payload, expected_sku="Ascend950DT_9582")

    bad_bw = json.loads(json.dumps(payload))
    bad_bw["tiers"]["intra_node"]["operations"]["all_reduce"]["bandwidth_gbps"] = 999.0
    with pytest.raises(PacketError, match="calibrated_fabric_reciprocal_mismatch"):
        load_calibrated_fabric_profile(bad_bw)


def test_onboarding_contracts_sku_operator_and_subgraph_json_guards(monkeypatch, tmp_path):
    from mindie_agent.sim.observations.subgraph_parity import _JsonStreamReader
    from mindie_agent.sim.onboarding import contracts, operator_pipeline, sku_pipeline
    from mindie_agent.sim.schema.common import ModelingError

    # 1. contracts.py Layout S1 resolve_repo_root + repo_checkout_required outside git
    assert contracts.resolve_repo_root() == REPO_ROOT.resolve()
    wheel_dir = tmp_path / "site_packages"
    wheel_dir.mkdir()
    outcome = contracts.run_arch_governance_gate(repo_root=wheel_dir)
    assert outcome.passed is False and outcome.status == "repo_checkout_required"

    # 2. contracts.py narrows except Exception -> ModuleNotFoundError (real errors propagate)
    monkeypatch.setattr(
        contracts.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(RuntimeError("boom_tiling")),
    )
    with pytest.raises(RuntimeError, match="boom_tiling"):
        contracts.family_default_tiling_axes("attention", tile_dim=128)

    # 3. operator_pipeline.py records template lowering errors into violations
    class _BrokenCatalog:
        def ids(self, tier):
            return ("broken_tpl",) if tier == "K2" else ()

        def enumerate(self, tier, problem, dp, template_id=None):
            raise RuntimeError("lower_exploded")

    ok, detail, viols = operator_pipeline._verify_sim_owner(
        False, tmp_path / "fake.py", "broken_tpl", "broken_tpl", None, _BrokenCatalog(),
    )
    assert ok is False
    assert any("template_lower_error:broken_tpl:" in v and "lower_exploded" in v for v in viols)
    assert detail.get("errors")

    # 4. sku_pipeline.py arch_tag non-binary collapse & retired tools/bench_l0_primitives.py
    assert sku_pipeline._arch_tag_for_preset("npu_arch_3510") == "arch35"
    assert sku_pipeline._arch_tag_for_preset("npu_arch_2201") == "arch22"
    assert sku_pipeline._arch_tag_for_preset("npu_arch_3600") == "arch36"
    assert sku_pipeline._arch_tag_for_preset("custom_ub") == "custom_ub"
    with pytest.raises(ModelingError, match="tools_bench_l0_primitives_retired"):
        sku_pipeline._run_live_l0_bench(
            "Ascend910_9362", "ep-a3", "camp-1", "9.3.0", tmp_path, 30, (0,), 2, None,
        )

    # 5. subgraph_parity.py malformed JSON raises structured invalid error & records _last_parse_error
    reader = _JsonStreamReader(io.StringIO("{bad_json: 1}"), "broken.json")
    with pytest.raises(ModelingError, match="trace_view_json_invalid:broken.json"):
        reader.decode_value()
    assert reader._last_parse_error
