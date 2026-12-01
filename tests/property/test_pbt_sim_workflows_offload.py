# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based invariants for `mindie_sim`, workflows (`model-advisor`/`model-ceiling`), and `offload`."""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import shlex
import sys
import typing
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.bridges.sim_context import parse_launch_script
from mindie_agent.check.checkpoint import scan_checkpoint_headers
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core import platform as core_platform
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.platform import check_local_ram_circuit_breaker
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.offload import executor as offload_executor
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    RemoteHostCandidate,
    route_workload,
)
from mindie_agent.remote.api import JobAction, RemoteJobRequest
from mindie_agent.remote.artifact_stream import ArtifactPushResult
from mindie_agent.remote.ops_exec import remote_job
from mindie_agent.remote.target import get_job_state, machines_json_path
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.public.workflow_facade import (
    _build_calibrated_solver_hardware,
    _extract_resource_scales,
    analyze_efficiency_4d,
    load_calibration_bundle,
    reconcile_calibration_bundle,
    solve_deployment_public,
)
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec
from mindie_agent.workflows import cli as wf_cli
from mindie_agent.workflows.api import CampaignState, WorkflowRunOptions
from mindie_agent.workflows.calibrate_stack import discover_calibration_bundle
from mindie_agent.workflows.kernel import validate_workflow_model_target
from mindie_agent.workflows.model_advisor import (
    AdvisorUsageError,
    _compute_pd_placement,
    compute_hbm_budget,
    inspect_model_blueprint,
    render_launch_sheets,
    resolve_sku_profile,
    run_model_advisor,
)
from mindie_agent.workflows.model_ceiling import (
    AnalyticalCellOutcome,
    CeilingGridCell,
    CeilingUsageError,
    ResolvedModelTarget,
    build_model_ceiling_campaign_spec,
    resume_model_ceiling,
    run_model_ceiling,
)

from remote.test_remote_ops import isolated_env as isolated_env
from remote.test_remote_ops import loopback_ssh as loopback_ssh

from ._pbt import (
    for_all,
    gen_calibration_bundle,
    gen_host_alias,
    gen_pd_topology,
    gen_ram_swap_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"

_TINY_DENSE_MODEL: dict[str, Any] = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 1,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 8192,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}

_VIS_DEV_RE = re.compile(r'export ASCEND_RT_VISIBLE_DEVICES="?([0-9,]+)"?')
_PORT_FLAG_RE = re.compile(r"--port\s+(\d+)")
_HCCL_PORT_RE = re.compile(r"export HCCL_IF_BASE_PORT=(\d+)")
_DP_RPC_PORT_RE = re.compile(r"--data-parallel-rpc-port\s+(\d+)")
_KV_XFER_RE = re.compile(r"--kv-transfer-config\s+'([^']+)'")


def _snapshot_tree_with_hashes(root: Path) -> dict[str, tuple[int, int, str]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns, digest)
    return snap


def _no_shrink(_value: Any) -> Iterator[Any]:
    return iter(())


def _extract_visible_devices(script_text: str) -> set[int]:
    m = _VIS_DEV_RE.search(script_text)
    assert m is not None, f"Missing ASCEND_RT_VISIBLE_DEVICES in script:\n{script_text}"
    return {int(tok) for tok in m.group(1).split(",") if tok}


def _extract_int_match(pattern: re.Pattern[str], script_text: str, label: str) -> int:
    m = pattern.search(script_text)
    assert m is not None, f"Missing {label} in script:\n{script_text}"
    return int(m.group(1))


def _extract_kv_cfg(script_text: str) -> dict[str, Any]:
    m = _KV_XFER_RE.search(script_text)
    assert m is not None, f"Missing --kv-transfer-config in script:\n{script_text}"
    return dict(json.loads(m.group(1)))


def _make_tiny_checkpoint(base: Path, name: str = "tiny_llama_1l") -> Path:
    ckpt = base / name
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(_TINY_DENSE_MODEL, indent=2), encoding="utf-8")
    return ckpt


def _write_fake_meminfo(
    path: Path,
    *,
    mem_total_mb: int,
    mem_avail_mb: int,
    swap_total_mb: int,
    swap_used_mb: int,
) -> Path:
    swap_free_mb = max(0, swap_total_mb - swap_used_mb)
    content = (
        f"MemTotal:       {mem_total_mb * 1024} kB\n"
        f"MemFree:        {mem_avail_mb * 1024} kB\n"
        f"MemAvailable:   {mem_avail_mb * 1024} kB\n"
        f"SwapTotal:      {swap_total_mb * 1024} kB\n"
        f"SwapFree:       {swap_free_mb * 1024} kB\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# rc3b P1-1: Calibration overlay monotonicity & zero _data/ mutation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_1_calibration_overlay_monotonic_and_zero_data_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive compute/HBM scaling factors shift latency/throughput monotonically with zero `_data/` writes."""
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    data_before = _snapshot_tree_with_hashes(SIM_DATA_DIR)
    assert data_before, 'Expected bundled files under mindie_agent/sim/_data/'
    base_cases: dict[str, dict[str, Any]] = {}

    def _get_base_case(sku: str) -> dict[str, Any]:
        cached = base_cases.get(sku)
        if cached is None:
            cached = compose_case(
                _TINY_DENSE_MODEL,
                sku,
                layers=1,
                tp=1,
                dp=1,
                ep=1,
                pp=1,
                prompt_tokens=64,
                output_tokens=8,
                concurrency=1,
            )
            base_cases[sku] = cached
        return cached

    def _bundle(sku: str, cube_scale: float, hbm_scale: float, families: list[str]) -> dict[str, Any]:
        return {
            "schema": "mindie-calibration-bundle/1",
            "bundle_tier": "phase_b_sim_aligned",
            "target_stack": {"sku": sku},
            "resource_scales": {"cube_scale": cube_scale, "hbm_scale": hbm_scale},
            "sim_alignment": {"present": True, "covered_families": families},
        }

    checked_solver_hw_skus: set[str] = set()

    def _check(sample: dict[str, Any]) -> None:
        sku = str(sample["sku"])
        c_slow = round(max(0.1, float(sample["compute_scale"]) * 0.65), 4)
        h_slow = round(max(0.1, float(sample["hbm_scale"]) * 0.65), 4)
        c_fast = round(min(10.0, float(sample["compute_scale"]) * 1.45), 4)
        h_fast = round(min(10.0, float(sample["hbm_scale"]) * 1.45), 4)
        assert c_fast > c_slow and h_fast > h_slow

        fams = list(sample["families"])
        slow_bundle = _bundle(sku, c_slow, h_slow, fams)
        fast_bundle = _bundle(sku, c_fast, h_fast, fams)

        if sku not in checked_solver_hw_skus:
            slow_hw, _, slow_keys, slow_warns = _build_calibrated_solver_hardware(
                sku, load_calibration_bundle(slow_bundle, target_sku=sku)
            )
            fast_hw, _, fast_keys, fast_warns = _build_calibrated_solver_hardware(
                sku, load_calibration_bundle(fast_bundle, target_sku=sku)
            )
            assert slow_hw is not None and fast_hw is not None
            assert not slow_warns and not fast_warns
            assert "resource.cube.scale" in slow_keys and "resource.hbm.scale" in slow_keys
            assert "resource.cube.scale" in fast_keys and "resource.hbm.scale" in fast_keys
            assert fast_hw["device"]["rates"]["hbm"] > slow_hw["device"]["rates"]["hbm"]
            for dtype_key, slow_peak in slow_hw["device"]["compute_peaks"].items():
                assert fast_hw["device"]["compute_peaks"][dtype_key] > slow_peak
            checked_solver_hw_skus.add(sku)

        case_doc = _get_base_case(sku)
        slow_eff = analyze_efficiency_4d(
            case_doc,
            sku=sku,
            calibration_bundle=slow_bundle,
            phase="decode",
            tokens=1,
            context=32,
            sequences=1,
        )
        fast_eff = analyze_efficiency_4d(
            case_doc,
            sku=sku,
            calibration_bundle=fast_bundle,
            phase="decode",
            tokens=1,
            context=32,
            sequences=1,
        )

        assert slow_eff["provenance"] == "user-calibrated-bundle"
        assert fast_eff["provenance"] == "user-calibrated-bundle"
        assert slow_eff["calibration_overlay"]["applied"] is True
        assert fast_eff["calibration_overlay"]["applied"] is True
        assert slow_eff["dev_zero_ctx_verified"] is True
        assert fast_eff["dev_zero_ctx_verified"] is True

        slow_ms = float(slow_eff["roofline"]["realized_ms"])
        fast_ms = float(fast_eff["roofline"]["realized_ms"])
        assert slow_ms > 0.0 and fast_ms > 0.0
        assert fast_ms <= slow_ms + 1e-9, (
            f"Faster overlay ({c_fast}, {h_fast}) increased step latency: {fast_ms} > {slow_ms}"
        )
        assert (1000.0 / fast_ms) >= (1000.0 / slow_ms) - 1e-9
        assert float(fast_eff["roofline"]["hbm_ideal_ms"]) <= float(slow_eff["roofline"]["hbm_ideal_ms"]) + 1e-9
        assert float(fast_eff["roofline"]["cube_ideal_ms"]) <= float(slow_eff["roofline"]["cube_ideal_ms"]) + 1e-9

    for_all(
        gen_calibration_bundle,
        _check,
        examples=10,
        name="p1_1_calibration_overlay_monotonic",
        shrink=_no_shrink,
    )
    assert _snapshot_tree_with_hashes(SIM_DATA_DIR) == data_before


# ---------------------------------------------------------------------------
# rc3b P2-1: Calibration bundle SKU identity guard
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p2_1_calibration_sku_guard_rejects_mismatch_missing_and_bogus() -> None:
    """Mismatched, missing, or unrecognized SKUs ALWAYS raise CALIBRATION_SKU_MISMATCH unless explicitly overridden."""
    bogus_skus = ("Ascend910B99", "Ascend910_9999", "Ascend950DT_9999", "Ascend910B0")

    def _gen(rng: random.Random) -> dict[str, Any]:
        base = gen_calibration_bundle(rng)
        base["bogus_sku"] = rng.choice(bogus_skus)
        return base

    def _check(sample: dict[str, Any]) -> None:
        target_sku = str(sample["sku"])
        other_sku = str(sample["other_sku"])
        bogus_sku = str(sample["bogus_sku"])
        scales = {"cube_scale": sample["compute_scale"], "hbm_scale": sample["hbm_scale"]}

        mismatch_bundle = {
            "schema": "mindie-calibration-bundle/1",
            "bundle_tier": "phase_a_empirical",
            "target_stack": {"sku": other_sku},
            "resource_scales": scales,
        }
        missing_sku_bundle = {
            "schema": "mindie-calibration-bundle/1",
            "bundle_tier": "phase_a_empirical",
            "target_stack": {"soc_arch": "A2"},
            "resource_scales": scales,
        }
        bogus_sku_bundle = {
            "schema": "mindie-calibration-bundle/1",
            "bundle_tier": "phase_a_empirical",
            "target_stack": {"sku": bogus_sku, "soc_arch": "A2"},
            "resource_scales": scales,
        }

        for bad_bundle in (mismatch_bundle, missing_sku_bundle, bogus_sku_bundle):
            with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
                load_calibration_bundle(bad_bundle, target_sku=target_sku)

            overridden = load_calibration_bundle(
                bad_bundle, target_sku=target_sku, allow_cross_sku_overlay=True
            )
            assert overridden["cross_sku_overlay"] is True
            assert overridden["provenance"] == "user-calibrated-bundle-cross-sku-warning"
            assert overridden["warnings"]

        with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
            solve_deployment_public(
                _TINY_DENSE_MODEL,
                sku=target_sku,
                calibration_bundle=mismatch_bundle,
                deployment_mode="colocated",
                num_devices=1,
            )

    for_all(
        _gen,
        _check,
        examples=15,
        name="p2_1_calibration_sku_guard",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# rc3b P1-3: Calibration honesty when sample_count == 0
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_3_reconcile_calibration_bundle_zero_sample_honesty() -> None:
    """Zero matched samples NEVER emit `phase_b_sim_aligned` and NEVER fabricate nominal `scale==1.0` overlays."""
    profiles = ascend_profiles()

    def _check(sample: dict[str, Any]) -> None:
        sku = str(sample["sku"])
        families = list(sample["families"])
        sample_count = int(sample["sample_count"])

        if sample_count == 0:
            # Adversarially claim phase_b_sim_aligned + nominal rate==nominal_rate with sample_count=0.
            bundle = {
                "schema": "mindie-calibration-bundle/1",
                "bundle_tier": "phase_b_sim_aligned",
                "target_stack": {"sku": sku},
                "empirical_summary": {
                    "l0_families": {
                        fam: {"p50_us": 42.0, "qualified": 0} for fam in families
                    }
                },
                "sim_alignment": {
                    "present": True,
                    "phase": "phase_b_sim_aligned",
                    "covered_families": families,
                },
                "resource_service_profile": {
                    "schema": "mindie-sim.resource-service-profile/1",
                    "hardware": sku,
                    "services": [
                        {
                            "id": f"nom:{sku}:cube",
                            "resources": ["cube"],
                            "supply": {
                                "kind": "absolute_rate",
                                "rate": 1.0e14,
                                "nominal_rate": 1.0e14,
                            },
                            "provenance": {"sample_count": 0},
                        },
                        {
                            "id": f"nom:{sku}:hbm",
                            "resources": ["hbm"],
                            "supply": {
                                "kind": "absolute_rate",
                                "rate": 1.0e12,
                                "nominal_rate": 1.0e12,
                            },
                            "provenance": {"sample_count": 0},
                        },
                    ],
                },
            }
            rec = reconcile_calibration_bundle(bundle, sku=sku)
            assert rec["phase"] == "phase_a_empirical"
            assert rec["bundle_tier"] == "phase_a_empirical"
            assert rec["provenance"] == "user-calibrated-empirical"
            align = rec["sim_alignment"]
            assert align["present"] is False
            assert align["phase"] == "phase_a_empirical"
            assert align["sample_count"] == 0
            assert align["covered_families"] == []
            assert "sim_alignment_zero_matched_samples" in rec["warnings"]

            loaded = load_calibration_bundle(bundle, target_sku=sku)
            scales, hccl_bw, applied = _extract_resource_scales(loaded, profiles[sku])
            assert scales == {}, f"Fabricated nominal scales for 0-sample bundle: {scales}"
            assert hccl_bw is None
            assert applied == []
        else:
            bundle = {
                "schema": "mindie-calibration-bundle/1",
                "bundle_tier": "phase_a_empirical",
                "target_stack": {"sku": sku},
                "empirical_summary": {
                    "l0_families": {
                        fam: {
                            "meas_p50_us": round(100.0 / float(sample["compute_scale"]), 3),
                            "baseline_us": 100.0,
                            "qualified": sample_count,
                        }
                        for fam in families
                    }
                },
            }
            rec = reconcile_calibration_bundle(bundle, sku=sku)
            assert rec["phase"] == "phase_b_sim_aligned"
            assert rec["bundle_tier"] == "phase_b_sim_aligned"
            assert rec["sim_alignment"]["present"] is True
            assert rec["sim_alignment"]["sample_count"] == len(families)
            assert set(rec["sim_alignment"]["covered_families"]) == set(families)

    for_all(
        gen_calibration_bundle,
        _check,
        examples=20,
        name="p1_3_calibration_honesty",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# rc3b P1-5: PD Placement disjointness & 4-class port uniqueness
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_5_pd_placement_disjoint_devices_and_distinct_ports(tmp_path: Path) -> None:
    """All valid PD splits produce strictly disjoint visible devices and pairwise-distinct 4-class ports."""
    ckpt = _make_tiny_checkpoint(tmp_path)
    bp = inspect_model_blueprint(ckpt)
    sku_prof = resolve_sku_profile("Ascend910_9392")
    codec = VllmAscendLaunchCodec()

    def _check(topo: dict[str, Any]) -> None:
        ranks = int(topo["ranks_per_node"])
        p_cnt = int(topo["prefill_instances"])
        d_cnt = int(topo["decode_instances"])
        tp_p = int(topo["tp_p"])
        tp_d = int(topo["tp_d"])
        p_dies = p_cnt * tp_p
        d_dies = d_cnt * tp_d
        assert p_dies + d_dies <= ranks

        best_cfg = {
            "prefill_parallel": {"tp": tp_p, "dp": p_cnt, "ep": 1, "pp": 1},
            "decode_parallel": {"tp": tp_d, "dp": d_cnt, "ep": 1, "pp": 1},
            "p_to_d_ratio": f"{p_dies}:{d_dies}",
        }
        placement, runtime_binding, _warnings = _compute_pd_placement(
            best_cfg,
            num_cards=ranks,
            num_nodes=1,
            model_path="/models/synthetic-llama",
        )
        p_info = placement["prefill"]
        d_info = placement["decode"]

        # 1. Placement device pools strictly disjoint and bounded within node ranks.
        p_dev_set = set(p_info["device_ids"])
        d_dev_set = set(d_info["device_ids"])
        assert len(p_dev_set) == p_dies
        assert len(d_dev_set) == d_dies
        assert p_dev_set.isdisjoint(d_dev_set)
        assert (p_dev_set | d_dev_set).issubset(set(range(ranks)))

        # 2. All 4 port classes x 2 roles = 8 pairwise-distinct ports in placement.
        all_ports = [
            int(p_info["port"]),
            int(d_info["port"]),
            int(p_info["hccl_base_port"]),
            int(d_info["hccl_base_port"]),
            int(p_info["kv_port"]),
            int(d_info["kv_port"]),
            int(p_info["data_parallel_rpc_port"]),
            int(d_info["data_parallel_rpc_port"]),
        ]
        assert len(set(all_ports)) == 8, f"Port collision across 4 classes: {all_ports}"

        # 3. Render through VllmAscendLaunchCodec + render_launch_sheets and parse rendered scripts.
        plan = codec.render_launch_plan(
            {
                "role": "pd_disaggregated",
                "model_name": "synthetic-llama",
                "model_ref": "/models/synthetic-llama",
                "hardware_sku": "Ascend910_9392",
                "prefill_parallel": best_cfg["prefill_parallel"],
                "decode_parallel": best_cfg["decode_parallel"],
                "max_model_len": 4096,
                "max_num_seqs": 16,
            },
            runtime_binding=runtime_binding,
        )
        hbm = compute_hbm_budget(
            bp,
            sku_prof,
            tp=tp_p,
            pp=1,
            ep=1,
            dp=max(1, ranks // tp_p),
            max_model_len=4096,
            max_num_seqs=16,
        )
        strategy = {
            "tp": tp_p,
            "pp": 1,
            "ep": 1,
            "dp": max(1, ranks // tp_p),
            "world_size": ranks,
            "hbm": hbm,
            "sim_causal": best_cfg,
        }
        sheets = render_launch_sheets(
            bp,
            sku_prof,
            strategy,
            model_path="/models/synthetic-llama",
            max_model_len=4096,
            max_num_seqs=16,
            num_nodes=1,
            deployment_mode="pd_disaggregated",
            sim_launch_config={
                "stack": "vllm-ascend",
                "script": plan["prefill_script"],
                "scripts": plan["scripts"],
                "codec_verified": True,
            },
            pd_placement=placement,
        )
        p_script = sheets["vllm-ascend"]["scripts"]["prefill"]
        d_script = sheets["vllm-ascend"]["scripts"]["decode"]

        script_p_devs = _extract_visible_devices(p_script)
        script_d_devs = _extract_visible_devices(d_script)
        assert script_p_devs == p_dev_set
        assert script_d_devs == d_dev_set
        assert script_p_devs.isdisjoint(script_d_devs)

        p_port = _extract_int_match(_PORT_FLAG_RE, p_script, "--port")
        d_port = _extract_int_match(_PORT_FLAG_RE, d_script, "--port")
        p_hccl = _extract_int_match(_HCCL_PORT_RE, p_script, "HCCL_IF_BASE_PORT")
        d_hccl = _extract_int_match(_HCCL_PORT_RE, d_script, "HCCL_IF_BASE_PORT")
        p_kv_cfg = _extract_kv_cfg(p_script)
        d_kv_cfg = _extract_kv_cfg(d_script)
        assert p_kv_cfg["kv_role"] == "kv_producer"
        assert d_kv_cfg["kv_role"] == "kv_consumer"
        p_kv_port = int(p_kv_cfg["kv_port"])
        d_kv_port = int(d_kv_cfg["kv_port"])

        rendered_ports = [p_port, d_port, p_hccl, d_hccl, p_kv_port, d_kv_port]
        if p_cnt > 1:
            rendered_ports.append(
                _extract_int_match(_DP_RPC_PORT_RE, p_script, "--data-parallel-rpc-port")
            )
        if d_cnt > 1:
            rendered_ports.append(
                _extract_int_match(_DP_RPC_PORT_RE, d_script, "--data-parallel-rpc-port")
            )
        assert len(set(rendered_ports)) == len(rendered_ports), (
            f"Rendered PD scripts collided on ports: {rendered_ports}"
        )

    for_all(
        gen_pd_topology,
        _check,
        examples=50,
        name="p1_5_pd_placement_disjointness",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# rc3b P1-6: Single-role SLA normalization & serialize -> resume round-trip
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_p1_6_single_role_sla_normalization_and_resume_roundtrip(tmp_path: Path) -> None:
    """Arbitrary empty/None SLA values for the irrelevant PD role normalize and survive resume round-trip."""
    irrelevant_variants: tuple[Any, ...] = (
        None,
        [],
        (),
        [None],
        [None, None],
        [None, None, None],
        (None, None),
    )

    def _gen(rng: random.Random) -> dict[str, Any]:
        return {
            "mode": rng.choice(("pd_prefill", "pd_decode")),
            "irrelevant_sla": rng.choice(irrelevant_variants),
            "relevant_sla": round(rng.uniform(15.0, 1500.0), 1),
            "inject_legacy_none_list": rng.choice((False, True)),
            "idx": rng.randint(1, 999999),
        }

    counter = {"n": 0}

    def _check(sample: dict[str, Any]) -> None:
        counter["n"] += 1
        mode = str(sample["mode"])
        irrelevant = sample["irrelevant_sla"]
        relevant = float(sample["relevant_sla"])
        cid = f"pbt_sla_{counter['n']:03d}_{sample['idx']}"
        state_dir = tmp_path / cid / "state"
        eval_calls = {"count": 0}

        def _fake_eval(
            cell: CeilingGridCell,
            _model: ResolvedModelTarget,
            _overlay: Mapping[str, Any] | None,
            *,
            allow_cross_sku_overlay: bool,
            solve_kwargs: Mapping[str, Any],
        ) -> AnalyticalCellOutcome:
            del allow_cross_sku_overlay, solve_kwargs
            eval_calls["count"] += 1
            return AnalyticalCellOutcome(
                feasible=True, provenance="sim-builtin-baseline",
                metrics={
                    "ttft_ms": 100.0 if cell.deployment_mode != "pd_decode" else None,
                    "tpot_ms": 20.0 if cell.deployment_mode != "pd_prefill" else None,
                    "goodput_output_tps_per_die": 80.0,
                    "goodput_prefill_tps_per_die": 600.0,
                    "max_batch_feasible": 16,
                    "hbm_used_gib_per_die": 24.0, "hbm_capacity_gib_per_die": 64.0,
                    "hbm_utilization": 0.375, "hbm_usable_gib_per_die": 64.0,
                },
            )

        sla_kwargs: dict[str, Any] = (
            {"ttft_sla_ms": relevant, "tpot_sla_ms": irrelevant}
            if mode == "pd_prefill"
            else {"ttft_sla_ms": irrelevant, "tpot_sla_ms": relevant}
        )
        summary = run_model_ceiling(
            model=_TINY_DENSE_MODEL,
            sku="Ascend910_9392",
            deployment_mode=mode,
            num_devices=2,
            contexts="512:64",
            mode="modeling",
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            cell_evaluator=_fake_eval,
            **sla_kwargs,
        )
        assert summary.state is CampaignState.SUCCEEDED
        assert eval_calls["count"] == 1

        if sample["inject_legacy_none_list"]:
            db_path = state_dir / cid / "campaign.sqlite3"
            irrelevant_key = "tpot_sla_ms" if mode == "pd_prefill" else "ttft_sla_ms"
            conn = open_database(db_path, policy=SqlitePolicy(create=False))
            try:
                (canonical_spec,) = conn.execute(
                    "SELECT spec_canonical_json FROM campaigns WHERE campaign_id = ?", (cid,)
                ).fetchone()
                spec_doc = json.loads(canonical_spec)
                assert spec_doc["metadata"]["deployment_mode"] == mode
                spec_doc["metadata"][irrelevant_key] = [None, None]
                legacy = json.dumps(spec_doc, sort_keys=True, separators=(",", ":"))
                conn.execute(
                    "UPDATE campaigns SET spec_canonical_json = ?, spec_sha256 = ? WHERE campaign_id = ?",
                    (legacy, hashlib.sha256(legacy.encode()).hexdigest(), cid),
                )
                conn.commit()
            finally:
                conn.close()

        resumed = resume_model_ceiling(
            cid,
            options=WorkflowRunOptions(state_dir=state_dir),
            cell_evaluator=_fake_eval,
        )
        assert resumed.state is CampaignState.SUCCEEDED
        assert eval_calls["count"] == 1, "Resume must skip already-succeeded cells with 0 duplicate evals"

        # Negative boundary: positive SLA on the irrelevant role must still raise INVALID_SLA_FOR_MODE.
        bad_kwargs = (
            {"ttft_sla_ms": relevant, "tpot_sla_ms": 50.0}
            if mode == "pd_prefill"
            else {"ttft_sla_ms": 500.0, "tpot_sla_ms": relevant}
        )
        with pytest.raises(CeilingUsageError) as exc_info:
            build_model_ceiling_campaign_spec(
                model=_TINY_DENSE_MODEL,
                sku="Ascend910_9392",
                deployment_mode=mode,
                num_devices=2,
                contexts="512:64",
                **bad_kwargs,
            )
        assert exc_info.value.error_code == "INVALID_SLA_FOR_MODE"

    for_all(
        _gen,
        _check,
        examples=12,
        name="p1_6_single_role_sla_resume_roundtrip",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# rc3b P2-3: VllmAscendLaunchCodec <-> parse_launch_script round-trip
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p2_3_launch_codec_and_parse_launch_script_roundtrip(tmp_path: Path) -> None:
    """Rendered scripts across colocated/pd_prefill/pd_decode/pd_disaggregated parse back with exact role."""
    codec = VllmAscendLaunchCodec()

    def _gen(rng: random.Random) -> dict[str, Any]:
        tp = rng.choice((1, 2, 4, 8))
        dp = rng.choice((1, 2, 4))
        pp = rng.choice((1, 2))
        ep = rng.choice((1, tp * dp))
        return {
            "role": rng.choice(("colocated", "pd_prefill", "pd_decode", "pd_disaggregated")),
            "sku": rng.choice(("Ascend910B4", "Ascend910_9392", "Ascend950DT_9582")),
            "tp": tp,
            "dp": dp,
            "pp": pp,
            "ep": ep,
            "port": rng.randrange(8000, 40000, 10),
            "kv_port": rng.randrange(20000, 50000, 10),
            "kv_connector": rng.choice(("MooncakeConnectorV2", "MooncakeConnector", "NixlConnector")),
            "max_model_len": rng.choice((2048, 4096, 8192, 32768)),
            "write_file": rng.random() < 0.25,
        }

    file_counter = {"n": 0}

    def _verify_pair(
        script: str,
        *,
        expected_mode: str,
        expected_tp: int,
        expected_dp: int,
        expected_pp: int,
        expected_ep: int,
        write_file: bool,
    ) -> None:
        ingress = codec.parse_launch_config(script)
        assert ingress.parallel.tp == expected_tp
        assert ingress.parallel.dp == expected_dp
        assert ingress.parallel.pp == expected_pp
        assert ingress.parallel.ep == expected_ep
        if expected_mode == "colocated":
            assert ingress.deployment_mode_hint is None
        else:
            assert ingress.deployment_mode_hint == expected_mode

        if write_file:
            file_counter["n"] += 1
            script_path = tmp_path / f"launch_{file_counter['n']}.sh"
            script_path.write_text(script, encoding="utf-8")
            parsed = parse_launch_script(script_path, is_inline_cmd=False)
        else:
            parsed = parse_launch_script(script, is_inline_cmd=True)

        assert parsed.deployment_mode == expected_mode, (
            f"Expected deployment_mode={expected_mode!r}, got {parsed.deployment_mode!r}"
        )
        assert parsed.framework == "vllm"
        assert parsed.tp == expected_tp
        assert parsed.dp == expected_dp
        if expected_pp > 1:
            assert parsed.pp == expected_pp
        if expected_ep > 1:
            assert parsed.ep == expected_ep

    def _check(sample: dict[str, Any]) -> None:
        role = str(sample["role"])
        tp = int(sample["tp"])
        dp = int(sample["dp"])
        pp = int(sample["pp"])
        ep = int(sample["ep"])
        facts: dict[str, Any] = {
            "role": role,
            "model_name": "synthetic-model",
            "model_ref": "/models/synthetic-model",
            "hardware_sku": sample["sku"],
            "tp": tp,
            "dp": dp,
            "pp": pp,
            "ep": ep,
            "max_model_len": sample["max_model_len"],
            "max_num_seqs": 32,
            "kv_transfer_config": {
                "kv_connector": sample["kv_connector"],
                "kv_port": sample["kv_port"],
            },
        }
        binding = {"port": sample["port"]}
        if role == "pd_disaggregated":
            facts["prefill_parallel"] = {"tp": tp, "dp": dp, "pp": pp, "ep": ep}
            facts["decode_parallel"] = {"tp": tp, "dp": dp, "pp": pp, "ep": ep}
            binding = {
                "prefill": {"port": sample["port"]},
                "decode": {"port": int(sample["port"]) + 1},
            }

        plan = codec.render_launch_plan(facts, runtime_binding=binding)
        if role == "pd_disaggregated":
            _verify_pair(
                plan["prefill_script"],
                expected_mode="pd_prefill",
                expected_tp=tp,
                expected_dp=dp,
                expected_pp=pp,
                expected_ep=ep,
                write_file=bool(sample["write_file"]),
            )
            _verify_pair(
                plan["decode_script"],
                expected_mode="pd_decode",
                expected_tp=tp,
                expected_dp=dp,
                expected_pp=pp,
                expected_ep=ep,
                write_file=bool(sample["write_file"]),
            )
        else:
            _verify_pair(
                plan["script"],
                expected_mode=role,
                expected_tp=tp,
                expected_dp=dp,
                expected_pp=pp,
                expected_ep=ep,
                write_file=bool(sample["write_file"]),
            )

    for_all(
        _gen,
        _check,
        examples=50,
        name="p2_3_launch_codec_roundtrip",
        shrink=_no_shrink,
    )

    # Also verify explicit kv_both disaggregation parses cleanly as pd_disaggregated in both parsers.
    kv_both_cmd = (
        'vllm serve "/models/synthetic" --tensor-parallel-size 2 --data-parallel-size 2 '
        '--kv-transfer-config \'{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_both"}\''
    )
    assert codec.parse_launch_config(kv_both_cmd).deployment_mode_hint == "pd_disaggregated"
    assert parse_launch_script(kv_both_cmd, is_inline_cmd=True).deployment_mode == "pd_disaggregated"


# ---------------------------------------------------------------------------
# RT-LIVE-011 (Active Green slice): Local RAM breaker & Tier-A/B CPU offload
# ---------------------------------------------------------------------------


@pytest.mark.tier0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux procfs telemetry")
def test_pbt_rt_live_011_ram_breaker_and_cpu_offload_no_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`avail_ram < budget` ALWAYS trips the local RAM circuit breaker; Tier-A/B `--target auto` offloads CPU-only."""
    meminfo_path = tmp_path / "proc_meminfo"
    monkeypatch.setattr(core_platform, "_PROC_MEMINFO_PATH", meminfo_path)

    def _check(snap: dict[str, Any]) -> None:
        mem_total_mb = int(snap["mem_total_mb"])
        mem_avail_mb = int(snap["mem_avail_mb"])
        swap_total_mb = int(snap["swap_total_mb"])
        swap_used_mb = int(snap["swap_used_mb"])
        swap_used_pct = float(snap["swap_used_pct"])
        budget_mb = int(snap["budget_mb"])

        _write_fake_meminfo(
            meminfo_path,
            mem_total_mb=mem_total_mb,
            mem_avail_mb=mem_avail_mb,
            swap_total_mb=swap_total_mb,
            swap_used_mb=swap_used_mb,
        )
        budget_bytes = budget_mb * 1024 * 1024
        avail_bytes = mem_avail_mb * 1024 * 1024
        ram_res = check_local_ram_circuit_breaker(min_available_bytes=budget_bytes)
        assert ram_res.available_bytes == avail_bytes
        assert ram_res.total_bytes == mem_total_mb * 1024 * 1024
        assert ram_res.swap_used_bytes == swap_used_mb * 1024 * 1024

        half_budget_gib = (budget_mb / 1024.0) / 2.0
        local_probe = LocalProbeSnapshot(
            cpu_count=4,
            total_ram_gib=mem_total_mb / 1024.0,
            available_ram_gib=mem_avail_mb / 1024.0,
            c11_accel_available=False,
            c11_accel_active=False,
        )
        policy_local = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="sim",
            command_name="solve",
            target="local",
            work_units=16,
            per_worker_ram_gib=half_budget_gib,
            reserve_ram_gib=half_budget_gib,
        )

        if avail_bytes < budget_bytes:
            assert ram_res.ok is False
            with pytest.raises(LocalRamCircuitBreakerError) as exc_info:
                route_workload(
                    policy_local,
                    local_probe=local_probe,
                    machines=(),
                    ram_checker=check_local_ram_circuit_breaker,
                )
            assert exc_info.value.error_code == "LOCAL_RAM_CIRCUIT_BREAKER"
        elif swap_used_pct < 80.0:
            assert ram_res.ok is True
            dec_local = route_workload(
                policy_local,
                local_probe=local_probe,
                machines=(),
                ram_checker=check_local_ram_circuit_breaker,
            )
            assert dec_local.location == "local"
            assert dec_local.lease_injection is None
            assert dec_local.resolved_jobs >= 1

        # Tier-A/B stronger remote Linux host under `--target auto`: ALWAYS CPU-only offload, lease_injection=None.
        candidates = tuple(
            RemoteHostCandidate(
                host_id=str(h["alias"]),
                ssh_host=str(h["alias"]),
                os_family=str(h["os"]),
                reachable=True,
                cpu_cores=int(h["cpu_cores"]),
                ram_gib=float(h["memory_total_mb"]) / 1024.0,
                c11_compiler_available=True,
            )
            for h in snap["remote_hosts"]
        )
        for tier in (WorkloadTier.T1, WorkloadTier.T2):
            policy_auto = OffloadPolicy(
                tier=tier,
                command_domain="sim",
                command_name="solve",
                target="auto",
                work_units=16,
            )
            dec = route_workload(
                policy_auto,
                local_probe=local_probe,
                machines=candidates,
                ram_checker=check_local_ram_circuit_breaker,
            )
            assert dec.location == "remote"
            assert dec.target_host == candidates[0].host_id
            assert dec.lease_injection is None
            assert dec.use_subreaper_background is False

    for_all(
        gen_ram_swap_snapshot,
        _check,
        examples=50,
        name="rt_live_011_ram_breaker_and_cpu_offload",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# Pending Merge (p1c-t4) TRUE-RED Properties
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_codex25_model_advisor_host_prefix_stripped_pending_merge(tmp_path: Path) -> None:
    """Codex #25: `model-advisor --model alias:/models/...` launch scripts MUST NOT contain `alias:/` prefix."""
    base_ckpt = _make_tiny_checkpoint(tmp_path, "remote_template_ckpt")
    base_scan = scan_checkpoint_headers(base_ckpt)

    def _gen(rng: random.Random) -> dict[str, str]:
        alias = gen_host_alias(rng)
        model_slug = rng.choice(("qwen3-32b", "deepseek-v3", "llama3-70b", "glm4-9b"))
        sub_id = rng.randint(1, 999)
        return {"alias": alias, "remote_path": f"/models/{model_slug}-{sub_id}"}

    counter = {"n": 0}

    def _check(sample: dict[str, str]) -> None:
        counter["n"] += 1
        alias = sample["alias"]
        remote_path = sample["remote_path"]
        model_spec = f"{alias}:{remote_path}"
        cid = f"pbt_codex25_{counter['n']:03d}"
        state_dir = tmp_path / cid / "state"
        out_dir = tmp_path / cid / "out"

        def _fake_remote_runner(
            target_host: str, _script: str, payload: dict[str, Any]
        ) -> Mapping[str, Any]:
            assert target_host == alias
            assert payload["model_path"] == remote_path
            return {**base_scan, "model_path": remote_path}

        summary = run_model_advisor(
            model=model_spec,
            sku="Ascend910_9392",
            num_cards=8,
            num_nodes=1,
            max_model_len=4096,
            max_num_seqs=16,
            use_sim=False,
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            remote_runner=_fake_remote_runner,
        )
        assert summary.state is CampaignState.SUCCEEDED
        report = json.loads((out_dir / "advisor_report.v1.json").read_text(encoding="utf-8"))
        sheets = report["launch_sheets"]
        host_prefix = f"{alias}:"

        vllm_script = str(sheets["vllm-ascend"]["script"])
        sglang_script = str(sheets["SGLang"]["script"])
        mindie_weight_path = str(
            sheets["MindIE-LLM"]["config_json"]["ModelDeployConfig"]["ModelConfig"][0]["modelWeightPath"]
        )

        assert host_prefix not in vllm_script, (
            f"vllm-ascend launch script leaked host prefix {host_prefix!r}: {vllm_script}"
        )
        assert remote_path in vllm_script
        assert host_prefix not in sglang_script, (
            f"SGLang launch script leaked host prefix {host_prefix!r}: {sglang_script}"
        )
        assert remote_path in sglang_script
        assert mindie_weight_path == remote_path, (
            f"MindIE-LLM modelWeightPath leaked host prefix: {mindie_weight_path!r}"
        )

    for_all(
        _gen,
        _check,
        examples=10,
        name="codex25_model_advisor_host_prefix_stripped",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux procfs telemetry")
def test_pbt_rt_live_011_swap_pressure_circuit_breaker_pending_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-LIVE-011: Whenever `swap_used_pct >= 80%`, local RAM+Swap circuit breaker MUST trip."""
    meminfo_path = tmp_path / "proc_meminfo_swap"
    monkeypatch.setattr(core_platform, "_PROC_MEMINFO_PATH", meminfo_path)

    def _gen_high_swap(rng: random.Random) -> dict[str, Any]:
        snap = gen_ram_swap_snapshot(rng)
        swap_total = max(4096, int(snap["swap_total_mb"]) or 4096)
        swap_used = rng.randint(int(swap_total * 0.80) + 1, swap_total)
        budget_mb = int(snap["budget_mb"])
        mem_total = max(int(snap["mem_total_mb"]), budget_mb * 2)
        mem_avail = rng.randint(budget_mb, mem_total)
        return {
            **snap,
            "mem_total_mb": mem_total,
            "mem_avail_mb": mem_avail,
            "swap_total_mb": swap_total,
            "swap_used_mb": swap_used,
            "swap_used_pct": round(100.0 * swap_used / swap_total, 2),
        }

    def _check(snap: dict[str, Any]) -> None:
        assert snap["swap_used_pct"] >= 80.0
        _write_fake_meminfo(
            meminfo_path,
            mem_total_mb=int(snap["mem_total_mb"]),
            mem_avail_mb=int(snap["mem_avail_mb"]),
            swap_total_mb=int(snap["swap_total_mb"]),
            swap_used_mb=int(snap["swap_used_mb"]),
        )
        budget_bytes = int(snap["budget_mb"]) * 1024 * 1024
        ram_res = check_local_ram_circuit_breaker(min_available_bytes=budget_bytes)
        assert ram_res.available_bytes >= budget_bytes
        assert ram_res.swap_saturated is True
        assert ram_res.ok is False, (
            f"Swap pressure {snap['swap_used_pct']}% >= 80% failed to trip local RAM+Swap breaker"
        )

    for_all(
        _gen_high_swap,
        _check,
        examples=20,
        name="rt_live_011_swap_pressure_breaker",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_rt_live_011_workflow_offload_domain_pending_merge() -> None:
    """RT-LIVE-011: `OffloadPolicy.command_domain` supports `'workflow'` and offloads CPU-only with no NPU lease."""
    hints = typing.get_type_hints(OffloadPolicy)
    allowed_domains = typing.get_args(hints["command_domain"])
    assert "workflow" in allowed_domains, (
        f"OffloadPolicy.command_domain missing 'workflow'; declared domains={allowed_domains!r}"
    )

    def _check(snap: dict[str, Any]) -> None:
        candidates = tuple(
            RemoteHostCandidate(
                host_id=str(h["alias"]),
                ssh_host=str(h["alias"]),
                os_family=str(h["os"]),
                reachable=True,
                cpu_cores=int(h["cpu_cores"]),
                ram_gib=float(h["memory_total_mb"]) / 1024.0,
                c11_compiler_available=True,
            )
            for h in snap["remote_hosts"]
        )
        policy = OffloadPolicy(
            tier=WorkloadTier.T2,
            command_domain="workflow",  # type: ignore[arg-type]
            command_name="model-ceiling",
            target="auto",
            work_units=16,
        )
        dec = route_workload(policy, machines=candidates)
        assert dec.location == "remote"
        assert dec.target_host == candidates[0].host_id
        assert dec.lease_injection is None
        assert dec.use_subreaper_background is False

    for_all(
        gen_ram_swap_snapshot,
        _check,
        examples=20,
        name="rt_live_011_workflow_offload_domain",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# Offload Executor Class-Level Invariants (P1-6, P1-7, P2-4)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p2_4_space_containing_interpreter_paths_preserved_verbatim() -> None:
    """P2-4: Candidate Python paths with spaces survive discovery quoting, parsing, and argv rewriting verbatim."""
    dir_words = ("my envs", "Ascend SDK", "team alpha", "py 3.12 runtime", "work dir")
    exe_names = ("python3", "python3.11", "python3.12", "python3.13")

    def _gen(rng: random.Random) -> dict[str, Any]:
        depth = rng.randint(1, 3)
        segments = [rng.choice(dir_words) + f" {rng.randint(1, 99)}" for _ in range(depth)]
        exe = rng.choice(exe_names)
        py_path = "/opt/" + "/".join(segments) + f"/bin/{exe}"
        ver = f"3.{rng.randint(11, 13)}.{rng.randint(0, 9)}"
        mod = rng.choice(
            (
                "mindie_sim",
                "mindie_profiler",
                "mindie_agent.workflows.model_advisor",
                "mindie_agent.workflows.model_ceiling",
            )
        )
        arg_with_space = f"/data/{rng.choice(dir_words)}/cfg {rng.randint(1, 50)}.json"
        return {"py_path": py_path, "ver": ver, "mod": mod, "arg": arg_with_space}

    def _check(sample: dict[str, Any]) -> None:
        py_path = str(sample["py_path"])
        ver = str(sample["ver"])
        mod = str(sample["mod"])
        arg = str(sample["arg"])

        # 1. Discovery command quotes requested_python without space-delimited word splitting.
        disc_cmd = offload_executor._build_remote_python_discovery_cmd(requested_python=py_path)
        assert "CANDS=" not in disc_cmd
        assert "for c in $CANDS" not in disc_cmd
        assert 'for c in "$@"' in disc_cmd
        assert shlex.quote(py_path) in disc_cmd

        # 2. Discovery parser preserves space-containing py_bin verbatim.
        def _runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> offload_executor.RemoteExecResult:
            assert shlex.quote(py_path) in cmd
            return offload_executor.RemoteExecResult(
                ok=True,
                exit_code=0,
                stdout=f"MINDIE_PY_PROBE|FOUND|{py_path}|{ver}\n",
                stderr="",
            )

        probe = offload_executor.discover_remote_python(
            "ascend-space-01",
            requested_python=py_path,
            remote_runner=_runner,
        )
        assert probe.meets_min_version is True
        assert probe.python_bin == py_path
        assert probe.version == ver

        # 3. Argv replacement + shlex shell round-trip preserves interpreter and args verbatim.
        orig_argv = ("python3", "-m", mod, "--config", arg)
        rewritten = offload_executor._apply_remote_python_to_argv(orig_argv, py_path)
        assert rewritten[0] == py_path
        assert rewritten[1:] == orig_argv[1:]
        shell_line = " ".join(shlex.quote(tok) for tok in rewritten)
        assert tuple(shlex.split(shell_line)) == rewritten

    for_all(
        _gen,
        _check,
        examples=35,
        name="p2_4_space_interpreter_paths_preserved",
        shrink=_no_shrink,
    )


@pytest.mark.tier1
@pytest.mark.usefixtures("loopback_ssh")
@pytest.mark.parametrize("exit_code", [0, 2, None])
def test_p1_7_background_promotion_keeps_remote_job_receipt(tmp_path: Path, exit_code: int | None) -> None:
    """Exercise completion and deadline reconciliation through real SSH worker and Subreaper jobs."""
    alias = "offload-worker"
    ssh_host = f"{alias}.example"
    upsert_machine(
        MachineRecord(alias=alias, ssh_host=ssh_host, ssh_user="tester"),
        path=machines_json_path(),
    )
    if exit_code is not None:
        command = shlex.join((
            sys.executable, "-c",
            f"import time; print('head', flush=True); time.sleep(1.25); print('tail'); raise SystemExit({exit_code})",
        ))
        result = offload_executor._default_remote_runner(alias, command, str(tmp_path), 5.0)
        assert result.job_id.startswith("job_")
        assert result.target_host == alias and result.target_key == f"{alias}:22:tester:host"
        assert result.exit_code == exit_code and result.ok is (exit_code == 0)
        assert result.status == ("completed" if exit_code == 0 else "failed")
        assert result.stdout == "head\ntail\n"
    else:
        policy = OffloadPolicy(
            tier=WorkloadTier.T2, command_domain="profiler", command_name="analyze",
            target=alias, work_units=16, outer_timeout_s=2.0, requires_zero_raw_pull=True,
        )
        dec = route_workload(
            policy, machines=(RemoteHostCandidate(alias, ssh_host, cpu_cores=64, ram_gib=256.0),),
        )
        receipt = offload_executor.execute_offloaded(
            policy, dec,
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(20)"],
            cwd=tmp_path, auto_sync_package=False,
        )
        job_id = receipt.remote_job_id
        assert job_id.startswith("job_")
        try:
            assert receipt.outcome is OutcomeState.UNKNOWN
            assert receipt.exit_code == int(ExitCode.UNCERTAIN)
            assert get_job_state(job_id).target_key == f"{alias}:22:tester:host"
            assert f"mindie remote job status --job-id {job_id} --target {alias}" in receipt.error_message
        finally:
            stopped = remote_job(RemoteJobRequest(JobAction.STOP, target=alias, job_id=job_id, grace_ms=100))
            assert not stopped.is_error and stopped.payload["state"] == "killed"



@pytest.mark.tier1
def test_pbt_p1_6_exact_digest_staging_and_worker_entry_point(tmp_path: Path) -> None:
    """Reject a stale build at the same version and smoke-test the staged worker entry point."""
    entry_points = (
        ("mindie-agent", "mindie_agent.workflows.model_advisor"),
        ("mindie-agent", "mindie_agent.workflows.model_ceiling"),
        ("mindie-sim", "mindie_sim"),
        ("mindie-profiler", "mindie_profiler"),
    )

    def _gen(rng: random.Random) -> dict[str, Any]:
        alias = gen_host_alias(rng)
        pkg_name, ep_mod = rng.choice(entry_points)
        stale_digest = hashlib.sha256(f"stale-{rng.randint(1, 9999)}".encode()).hexdigest()
        has_missing_dep = rng.choice((True, False))
        return {
            "alias": alias,
            "pkg_name": pkg_name,
            "ep_mod": ep_mod,
            "stale_digest": stale_digest,
            "has_missing_dep": has_missing_dep,
            "salt": rng.randint(1, 100_000),
        }

    counter = {"n": 0}

    def _check(sample: dict[str, Any]) -> None:
        counter["n"] += 1
        alias = str(sample["alias"])
        case_root = tmp_path / f"p16_{counter['n']}"
        src_dir = case_root / "src"
        for top in ("mindie_agent", "mindie_profiler", "mindie_sim"):
            (src_dir / top).mkdir(parents=True, exist_ok=True)
            (src_dir / top / "__init__.py").write_text(f"SALT = {sample['salt']}\n", encoding="utf-8")
            (src_dir / top / "__main__.py").write_text("def main(): pass\n", encoding="utf-8")
        wf_dir = src_dir / "mindie_agent" / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "__init__.py").write_text("", encoding="utf-8")
        (wf_dir / "model_advisor.py").write_text(f"SALT = {sample['salt']}\n", encoding="utf-8")
        (wf_dir / "model_ceiling.py").write_text(f"SALT = {sample['salt']}\n", encoding="utf-8")

        pkg_name = sample["pkg_name"]
        ep_mod = str(sample["ep_mod"])
        expected_digest = offload_executor._compute_local_package_tree_digest(pkg_name, source_root=case_root, package_version="0.2.0")
        assert expected_digest != sample["stale_digest"]

        pushes: list[str] = []
        cmds: list[str] = []

        def _fake_push(host: str, local_p: Path, remote_p: str) -> ArtifactPushResult:
            pushes.append(remote_p)
            return ArtifactPushResult(local_p.name, remote_p, local_p.stat().st_size, "c" * 64, False, "rpc_bin")

        def _stale_host_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> offload_executor.RemoteExecResult:
            cmds.append(cmd)
            if "importlib.metadata.version" in cmd:
                probe_json = {
                    "installed_ver": "0.2.0",
                    "installed_digest": sample["stale_digest"],
                    "has_module": True,
                    "unified_wheel": True,
                    "has_pip": True,
                    "has_venv": True,
                    "wheel_cache_dir": "/var/tmp/mindie-test/wheels",
                    "venv_root": "/var/tmp/mindie-test/venvs",
                    "digest_venv_ready": False,
                    "digest_venv_python": None,
                    "missing_runtime_deps": ["PyYAML"] if sample["has_missing_dep"] else [],
                    "has_entry_point": False,
                    "python_version": "3.12.7",
                    "python_version_info": [3, 12, 7],
                }
                return offload_executor.RemoteExecResult(True, 0, json.dumps(probe_json), "")
            if "pip install --no-deps --no-index" in cmd:
                return offload_executor.RemoteExecResult(True, 0, f"/var/tmp/mindie-test/venvs/{expected_digest[:16]}/bin/python\n", "")
            assert ep_mod in cmd and expected_digest in cmd and "yaml" in cmd and "packaging" in cmd
            return offload_executor.RemoteExecResult(True, 0, '{"ok": true}\n', "")

        sync_receipt = offload_executor.sync_remote_package(
            pkg_name, ">=0.2.0", target_host=alias, source_root=case_root, package_version="0.2.0",
            remote_runner=_stale_host_runner, push_file_fn=_fake_push, expected_digest=expected_digest, entry_point=ep_mod,
        )
        assert sync_receipt.mode == "wheel_installed"
        assert sync_receipt.remote_python_bin == f"/var/tmp/mindie-test/venvs/{expected_digest[:16]}/bin/python"
        assert any("mindie_agent-0.2.0-py3-none-any.whl" in p for p in pushes)
        if sample["has_missing_dep"]:
            assert any("pyyaml" in p.lower() for p in pushes)
        install_cmds = [c for c in cmds if "pip install --no-deps --no-index" in c]
        assert len(install_cmds) == 1 and "-m venv --without-pip --system-site-packages" in install_cmds[0] and expected_digest in install_cmds[0]

    for_all(
        _gen,
        _check,
        examples=20,
        name="p1_6_exact_digest_staging",
        shrink=_no_shrink,
    )


@pytest.mark.tier1
def test_pbt_rt_p2_011_unknown_bare_model_ids_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RT-P2-011: random unknown bare model IDs always fail rc=2 INVALID_ARGUMENTS across ceiling & advisor."""
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    alpha, counter = "abcdefghijklmnopqrstuvwxyz0123456789", {"n": 0}
    def _gen(rng: random.Random) -> str:
        return f"bogus{rng.choice(('_', '-', '.'))}{''.join(rng.choices(alpha, k=rng.randint(6, 12)))}_{rng.randint(100, 9999)}"
    def _check(bad_id: str) -> None:
        counter["n"] += 1
        st = tmp_path / f"st_{counter['n']}"
        with pytest.raises(CeilingUsageError) as exc_c:
            run_model_ceiling(model=bad_id, sku="Ascend910B4-1", options=WorkflowRunOptions(state_dir=st, dry_run=True))
        with pytest.raises(AdvisorUsageError) as exc_a:
            run_model_advisor(model=bad_id, sku="Ascend910B4-1", use_sim=False, options=WorkflowRunOptions(state_dir=st, dry_run=True))
        assert exc_c.value.error_code == "INVALID_ARGUMENTS" and exc_a.value.error_code == "INVALID_ARGUMENTS"
        for argv in (
            ["model-ceiling", "--model", bad_id, "--sku", "Ascend910B4-1", "--analytical-preview", "--dry-run", "--json"],
            ["model-advisor", "--model", bad_id, "--sku", "Ascend910B4-1", "--analytical-only", "--dry-run", "--json"],
        ):
            out = io.StringIO()
            assert wf_cli.main(argv, stdout=out, stderr=io.StringIO()) == int(ExitCode.USAGE_ERROR)
            assert json.loads(out.getvalue())["error_code"] == "INVALID_ARGUMENTS"
        assert not st.exists() and validate_workflow_model_target(bad_id, allow_unverified_model=True).source_kind == "unverified_identifier"
    for_all(_gen, _check, examples=16, name="rt_p2_011_unknown_bare_model_ids_rejected", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_rt_p2_012_calibration_autodiscovery_flat_and_nested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RT-P2-012: random valid SKU-matching bundles (flat/nested) auto-discover; invalid/mismatched ignored."""
    ckpt, skus, counter = tmp_path / "tiny_ckpt", ("Ascend910B4-1", "Ascend910_9392", "Ascend950DT_9582"), {"n": 0}
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 512, "intermediate_size": 1024, "num_hidden_layers": 1, "num_attention_heads": 8, "num_key_value_heads": 4, "vocab_size": 8192, "torch_dtype": "bfloat16"}), encoding="utf-8")
    def _mk(sku: str, ts: str) -> str:
        return json.dumps({"schema": "mindie-calibration-bundle/1", "schema_version": "mindie-calibration-bundle/1", "phase": "phase_b_sim_aligned", "generated_at_utc": ts, "target_stack": {"sku": sku, "framework": "vllm-ascend@0.11.0", "cann": "9.1"}, "sim_alignment": {"covered_families": ["matmul"], "baseline_fallback_families": ["fia"], "overlay_refs": {}}})
    def _gen(rng: random.Random) -> dict[str, Any]:
        sku = rng.choice(skus)
        return {"sku": sku, "other": rng.choice([s for s in skus if s != sku]), "nested": rng.random() < 0.5, "sub": f"d{rng.randint(1, 9)}/n{rng.randint(1, 9)}"}
    def _check(s: dict[str, Any]) -> None:
        counter["n"] += 1
        data_home = tmp_path / f"cal_{counter['n']}"
        cal_root = data_home / "calibrations"
        cal_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
        monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
        for name, txt in (("bad.json", "{broken"), ("wrong_sku.json", _mk(s["other"], "2026-12-30T00:00:00Z")), ("older.json", _mk(s["sku"], "2026-11-01T00:00:00Z"))):
            (cal_root / name).write_text(txt, encoding="utf-8")
        target = (cal_root / s["sub"] / "bundle.json") if s["nested"] else (cal_root / "freshest.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_mk(s["sku"], "2026-11-30T12:00:00Z"), encoding="utf-8")
        assert discover_calibration_bundle(s["sku"], data_home=data_home) == target
        out = io.StringIO()
        assert wf_cli.main(["model-ceiling", "--model", str(ckpt), "--sku", s["sku"], "--analytical-preview", "--dry-run", "--json"], stdout=out, stderr=io.StringIO()) == 0
        c_ov = json.loads(out.getvalue())["payload"]["calibration_overlay"]
        adv_out = tmp_path / f"adv_{counter['n']}"
        run_model_advisor(model=ckpt, sku=s["sku"], num_cards=8, max_model_len=1024, max_num_seqs=16, use_sim=False, out_dir=adv_out, options=WorkflowRunOptions(state_dir=tmp_path / f"ast_{counter['n']}"))
        a_ov = json.loads((adv_out / "advisor_report.v1.json").read_text(encoding="utf-8"))["calibration_overlay"]
        for ov in (c_ov, a_ov):
            assert ov["applied"] is True and ov["auto_discovered"] is True and Path(ov["bundle_path"]).resolve() == target.resolve()
    for_all(_gen, _check, examples=12, name="rt_p2_012_calibration_autodiscovery_flat_and_nested", shrink=_no_shrink)
