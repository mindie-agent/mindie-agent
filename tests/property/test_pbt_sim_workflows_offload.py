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
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import (
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
)
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.platform import (
    LocalRamCheckResult,
    PlatformKind,
    check_local_ram_circuit_breaker,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.integrations.sim_adapter import (
    load_sim_calibration_bundle,
    reconcile_sim_calibration_bundle,
    render_sim_launch_config,
    solve_sim_deployment,
)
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
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.launch import from_launch
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.workflows import cli as wf_cli
from mindie_agent.workflows.api import CampaignState, WorkflowRunOptions
from mindie_agent.workflows.calibrate_stack import discover_calibration_bundle
from mindie_agent.workflows.kernel import validate_workflow_model_target
from mindie_agent.workflows.model_advisor import (
    AdvisorUsageError,
    build_model_advisor_campaign_spec,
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
    validate_calibration_overlay,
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

_ORDERED_RANKS_RE = re.compile(r"export MINDIE_ORDERED_RANKS=([0-9,]+)")
_PORT_FLAG_RE = re.compile(r"--port\s+(\d+)")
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


def _extract_ordered_ranks(script_text: str) -> set[int]:
    m = _ORDERED_RANKS_RE.search(script_text)
    assert m is not None, f"Missing MINDIE_ORDERED_RANKS in script:\n{script_text}"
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


def _linux_ram_checker(meminfo: Path) -> partial[LocalRamCheckResult]:
    cgroup = meminfo.with_name("cgroup")
    cgroup.write_text("", encoding="ascii")
    return partial(
        check_local_ram_circuit_breaker,
        platform_override=PlatformKind.LINUX,
        meminfo_path=meminfo,
        cgroup_path=cgroup,
    )


# ---------------------------------------------------------------------------
# rc3b P1-1: Calibration overlay monotonicity & zero _data/ mutation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_1_calibration_rejects_unverified_scales_without_data_mutation(tmp_path: Path) -> None:
    """Legacy scalar overlays are rejected without writing packaged data."""
    data_before = _snapshot_tree_with_hashes(SIM_DATA_DIR)
    assert data_before

    def _check(sample: dict[str, Any]) -> None:
        sku = sample["sku"]
        bundle: dict[str, Any] = {
            "schema_version": "mindie-calibration-bundle/1",
            "phase": "phase_a_empirical",
            "privacy_verified": True,
            "target_stack": {"sku": sku},
            "artifacts": [],
            "resource_scales": {"cube_scale": sample["compute_scale"], "hbm_scale": sample["hbm_scale"]},
        }
        bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
        with pytest.raises(ValueError, match="CALIBRATION_FIREWALL_BLACKBOX_REJECTED"):
            assert_no_blackbox_luts(bundle)
        bundle_path = tmp_path / "blackbox_bundle.json"
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
        with pytest.raises(ModelingError, match="CALIBRATION_FIREWALL_BLACKBOX_REJECTED"):
            resolve_hardware_env(sku, calibration_bundle=Slot.of(bundle_path))

    for_all(gen_calibration_bundle, _check, examples=10, name="p1_1_reject_unverified_calibration_scales")
    assert _snapshot_tree_with_hashes(SIM_DATA_DIR) == data_before


# ---------------------------------------------------------------------------
# rc3b P2-1: Calibration bundle SKU identity guard
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p2_1_calibration_sku_guard_rejects_mismatch_missing_and_bogus(tmp_path: Path) -> None:
    """Mismatched, missing, or unrecognized SKUs ALWAYS fail closed unless explicitly overridden."""
    bogus_skus = ("Ascend910B99", "Ascend910_9999", "Ascend950DT_9999", "Ascend910B0")

    def _gen(rng: random.Random) -> dict[str, Any]:
        base = gen_calibration_bundle(rng)
        base["bogus_sku"] = rng.choice(bogus_skus)
        return base

    def _write_sealed(path: Path, sku_val: str | None) -> Path:
        arch = "A5" if sku_val and "950" in sku_val else ("A3" if sku_val and "910_" in sku_val else "A2")
        target_stack: dict[str, Any] = {"soc_arch": arch}
        if sku_val is not None:
            target_stack["sku"] = sku_val
        doc: dict[str, Any] = {
            "schema_version": "mindie-calibration-bundle/1",
            "phase": "phase_a_empirical",
            "privacy_verified": True,
            "target_stack": target_stack,
            "artifacts": [],
        }
        doc["bundle_sha256"] = canonical_bundle_sha256(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def _check(sample: dict[str, Any]) -> None:
        target_sku = str(sample["sku"])
        other_sku = str(sample["other_sku"])
        bogus_sku = str(sample["bogus_sku"])

        mismatch_path = _write_sealed(tmp_path / "mismatch.json", other_sku)
        missing_path = _write_sealed(tmp_path / "missing.json", None)
        bogus_path = _write_sealed(tmp_path / "bogus.json", bogus_sku)

        for bad_path in (mismatch_path, bogus_path):
            with pytest.raises(ValueError, match="calibration_bundle_sku_mismatch"):
                load_sim_calibration_bundle(bad_path, target_sku=target_sku)

            overridden = load_sim_calibration_bundle(
                bad_path, target_sku=target_sku, allow_cross_sku_overlay=True
            )
            assert overridden["cross_sku_overlay"] is True
            assert overridden["applied"] is True

        with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_UNAVAILABLE:sku"):
            load_sim_calibration_bundle(missing_path, target_sku=target_sku)

        with pytest.raises(ValueError, match="calibration_bundle_sku_mismatch"):
            solve_sim_deployment(
                "qwen3-8b",
                sku=target_sku,
                calibration_bundle=mismatch_path,
                deployment_mode="colocated",
                num_devices=1,
                layers=1,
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
def test_pbt_p1_3_reconcile_calibration_bundle_zero_sample_honesty(tmp_path: Path) -> None:
    """Zero matched samples NEVER apply calibration overrides and preserve baseline provenance."""

    def _check(sample: dict[str, Any]) -> None:
        sku = str(sample["sku"])
        families = list(sample["families"])
        sample_count = int(sample["sample_count"])

        bundle: dict[str, Any] = {
            "schema_version": "mindie-calibration-bundle/1",
            "phase": "phase_a_empirical",
            "privacy_verified": True,
            "target_stack": {"sku": sku},
            "artifacts": [],
            "empirical_summary": {
                "sample_count": 0 if sample_count == 0 else sample_count,
                "status": "diagnostic_only",
                "l0_families": {
                    fam: {"p50_us": 42.0, "qualified": 0 if sample_count == 0 else sample_count}
                    for fam in families
                },
            },
        }
        bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
        bundle_path = tmp_path / "zero_sample_bundle.json"
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

        rec = reconcile_sim_calibration_bundle(bundle_path, sku=sku)
        assert rec["schema"] == "mindie-sim.calibration-reconcile/2"
        assert rec["sku"] == sku
        assert rec["bundle_sha256"] == bundle["bundle_sha256"]
        assert rec["observed_subgraph_count"] == 0
        assert rec["status"] == "reconciled"

        hw = resolve_hardware_env(sku, calibration_bundle=Slot.of(bundle_path))
        receipt = hw.calibration_receipt.value
        assert receipt.bundle_admitted is True
        assert receipt.applied is False
        assert receipt.fabric_tiers_applied == ()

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
def test_pbt_p1_5_pd_placement_disjoint_devices_and_distinct_ports() -> None:
    """Rendered PD launch configurations assign disjoint ranks, exact parallelism, and round-trip via from_launch."""
    def _check(topo: dict[str, Any]) -> None:
        ranks = int(topo["ranks_per_node"])
        tp_p = int(topo["tp_p"])
        dp_p = int(topo["prefill_instances"])
        tp_d = int(topo["tp_d"])
        dp_d = int(topo["decode_instances"])
        p_devices = tp_p * dp_p
        d_devices = tp_d * dp_d

        prefill_cfg = render_sim_launch_config(
            {"model": "/models/synthetic-llama", "tp": tp_p, "dp": dp_p, "ep": 1, "pp": 1},
            runtime_binding={"ASCEND_RT_VISIBLE_DEVICES": ",".join(str(i) for i in range(p_devices))},
        )
        decode_cfg = render_sim_launch_config(
            {"model": "/models/synthetic-llama", "tp": tp_d, "dp": dp_d, "ep": 1, "pp": 1},
            runtime_binding={
                "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(i) for i in range(p_devices, p_devices + d_devices)),
            },
        )
        assert prefill_cfg["schema"] == "mindie-sim.launch-config/2"
        assert decode_cfg["schema"] == "mindie-sim.launch-config/2"
        p_ranks = {int(tok) for tok in prefill_cfg["env"]["ASCEND_RT_VISIBLE_DEVICES"].split(",")}
        d_ranks = {int(tok) for tok in decode_cfg["env"]["ASCEND_RT_VISIBLE_DEVICES"].split(",")}
        assert len(p_ranks) == p_devices
        assert len(d_ranks) == d_devices
        assert p_ranks.isdisjoint(d_ranks)
        assert (p_ranks | d_ranks).issubset(range(ranks))

        p_cmd = (
            f'{prefill_cfg["command"]} '
            f'--kv-transfer-config \'{{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer"}}\''
        )
        d_cmd = (
            f'{decode_cfg["command"]} '
            f'--kv-transfer-config \'{{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer"}}\''
        )
        p_spec, _ = from_launch(p_cmd, hardware="Ascend910_9392")
        d_spec, _ = from_launch(d_cmd, hardware="Ascend910_9392")
        assert (p_spec.parallel.tp, p_spec.parallel.dp, p_spec.workload.role) == (tp_p, dp_p, "pd_prefill")
        assert (d_spec.parallel.tp, d_spec.parallel.dp, d_spec.workload.role) == (tp_d, dp_d, "pd_decode")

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
# rc3b P2-3: render_sim_launch_config <-> from_launch round-trip
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p2_3_launch_codec_and_parse_launch_script_roundtrip(tmp_path: Path) -> None:
    """Rendered launch scripts across colocated/pd_prefill/pd_decode/pd_disaggregated round-trip via from_launch."""
    kv_role_by_mode = {
        "pd_prefill": "kv_producer",
        "pd_decode": "kv_consumer",
        "pd_disaggregated": "kv_both",
    }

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
        sku: str,
        expected_mode: str,
        expected_tp: int,
        expected_dp: int,
        expected_pp: int,
        expected_ep: int,
        expected_max_model_len: int,
        write_file: bool,
    ) -> None:
        source: Path | str = script
        if write_file:
            file_counter["n"] += 1
            source = tmp_path / f"launch_{file_counter['n']}.sh"
            source.write_text(script, encoding="utf-8", newline="\n")
        spec, receipt = from_launch(source, hardware=sku)
        assert receipt.spec_digest == spec.spec_digest
        assert receipt.resolved_fields
        assert spec.workload.role == (UNSET if expected_mode == "colocated" else expected_mode)
        assert spec.parallel.tp == expected_tp
        assert spec.parallel.dp == expected_dp
        assert spec.parallel.pp == (UNSET if expected_pp == 1 else expected_pp)
        assert spec.parallel.ep == (UNSET if expected_ep == 1 else expected_ep)
        assert spec.workload.max_model_len == expected_max_model_len

    def _check(sample: dict[str, Any]) -> None:
        role = str(sample["role"])
        tp = int(sample["tp"])
        dp = int(sample["dp"])
        pp = int(sample["pp"])
        ep = int(sample["ep"])
        base = render_sim_launch_config({
            "model": "/models/synthetic-model",
            "tp": tp,
            "dp": dp,
            "pp": pp,
            "ep": ep,
        })
        roles = ("pd_prefill", "pd_decode") if role == "pd_disaggregated" else (role,)
        for actual_role in roles:
            extra = [
                "--port", str(sample["port"]),
                "--max-model-len", str(sample["max_model_len"]),
                "--max-num-seqs", "32",
            ]
            if actual_role in kv_role_by_mode:
                kv_json = json.dumps({
                    "kv_connector": sample["kv_connector"],
                    "kv_role": kv_role_by_mode[actual_role],
                    "kv_port": sample["kv_port"],
                }, separators=(",", ":"))
                extra.extend(["--kv-transfer-config", kv_json])
            script = "export HCCL_OP_EXPANSION_MODE=AIV\n" + shlex.join([*base["argv"], *extra]) + "\n"
            _verify_pair(
                script,
                sku=str(sample["sku"]),
                expected_mode=actual_role,
                expected_tp=tp,
                expected_dp=dp,
                expected_pp=pp,
                expected_ep=ep,
                expected_max_model_len=int(sample["max_model_len"]),
                write_file=bool(sample["write_file"]),
            )

    for_all(
        _gen,
        _check,
        examples=50,
        name="p2_3_launch_codec_roundtrip",
        shrink=_no_shrink,
    )

    # Also verify explicit kv_both disaggregation parses cleanly as pd_disaggregated.
    kv_both_cmd = (
        'vllm serve "/models/synthetic" --tensor-parallel-size 2 --data-parallel-size 2 '
        '--kv-transfer-config \'{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_both"}\''
    )
    kv_both_spec, _ = from_launch(kv_both_cmd, hardware="Ascend910_9362")
    assert kv_both_spec.workload.role == "pd_disaggregated"
    assert (kv_both_spec.parallel.tp, kv_both_spec.parallel.dp) == (2, 2)


# ---------------------------------------------------------------------------
# RT-LIVE-011 (Active Green slice): Local RAM breaker & Tier-A/B CPU offload
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_rt_live_011_ram_breaker_and_cpu_offload_no_lease(tmp_path: Path) -> None:
    """`avail_ram < budget` ALWAYS trips the local RAM circuit breaker; Tier-A/B `--target auto` offloads CPU-only."""
    meminfo_path = tmp_path / "proc_meminfo"
    check_ram = _linux_ram_checker(meminfo_path)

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
        ram_res = check_ram(min_available_bytes=budget_bytes)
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
                    ram_checker=check_ram,
                )
            assert exc_info.value.error_code == "LOCAL_RAM_CIRCUIT_BREAKER"
        elif swap_used_pct < 80.0:
            assert ram_res.ok is True
            dec_local = route_workload(
                policy_local,
                local_probe=local_probe,
                machines=(),
                ram_checker=check_ram,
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
                available_ram_gib=float(h["memory_total_mb"]) / 1024.0,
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
                ram_checker=check_ram,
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
@pytest.mark.case_timeout(120)  # Ten campaigns each run a checkpoint scanner and a solver subprocess.
def test_pbt_codex25_model_advisor_host_prefix_stripped_pending_merge(tmp_path: Path) -> None:
    """Codex #25: `model-advisor --model alias:/models/...` launch scripts MUST NOT contain `alias:/` prefix."""
    base_ckpt = _make_tiny_checkpoint(tmp_path, "remote_template_ckpt")
    width = _TINY_DENSE_MODEL["hidden_size"]
    weight_bytes = 2 * width
    header = json.dumps({
        "model.layers.0.input_layernorm.weight": {
            "dtype": "BF16", "shape": [width], "data_offsets": [0, weight_bytes],
        },
    }).encode("utf-8")
    (base_ckpt / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(weight_bytes))
    scan_worker = tmp_path / "checkpoint_scan.py"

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

        def _run_checkpoint_worker(
            target_host: str, script: str, payload: dict[str, Any]
        ) -> Mapping[str, Any]:
            assert target_host == alias
            assert payload["model_path"] == remote_path
            scan_worker.write_text(script, encoding="utf-8")
            result = run_owned(ProcessSpec(
                argv=(sys.executable, "-I", "-B", str(scan_worker)),
                deadline=Deadline.from_timeout(5),
                stdin_bytes=json.dumps({**payload, "model_path": str(base_ckpt)}).encode("utf-8"),
            ))
            assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode("utf-8")
            return {**json.loads(result.stdout), "model_path": remote_path}

        summary = run_model_advisor(
            model=model_spec,
            sku="Ascend910_9392",
            num_cards=1,
            num_nodes=1,
            max_model_len=128,
            max_num_seqs=1,
            use_sim=False,
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            remote_runner=_run_checkpoint_worker,
        )
        assert summary.state is CampaignState.SUCCEEDED, summary.to_dict()
        report = json.loads((out_dir / "advisor_report.v1.json").read_text(encoding="utf-8"))
        assert report["checkpoint_verified"] is True
        assert report["model"]["host"] == alias
        assert report["model"]["model_path"] == remote_path
        sheets = report["launch_sheets"]
        host_prefix = f"{alias}:"

        vllm_script = str(sheets["vllm-ascend"]["script"])
        assert host_prefix not in vllm_script, (
            f"vllm-ascend launch script leaked host prefix {host_prefix!r}: {vllm_script}"
        )
        assert remote_path not in vllm_script
        assert ': "${MODEL_DIR:?}"' in vllm_script
        assert 'vllm serve "$MODEL_DIR"' in vllm_script

    for_all(
        _gen,
        _check,
        examples=10,
        name="codex25_model_advisor_host_prefix_stripped",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_rt_live_011_swap_pressure_circuit_breaker_pending_merge(tmp_path: Path) -> None:
    """RT-LIVE-011: Saturated Linux swap trips the circuit breaker when physical RAM lacks headroom."""
    meminfo_path = tmp_path / "proc_meminfo_swap"
    check_ram = _linux_ram_checker(meminfo_path)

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
        ram_res = check_ram(min_available_bytes=budget_bytes)
        ample_ram_mb = max(32768, 4 * snap["budget_mb"], snap["mem_total_mb"] / 4)
        ample_ram = snap["mem_avail_mb"] >= ample_ram_mb
        assert ram_res.available_bytes >= budget_bytes
        assert ram_res.swap_used_pct == snap["swap_used_pct"]
        assert ram_res.swap_saturated is (not ample_ram)
        assert ram_res.ok is ample_ram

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
                available_ram_gib=float(h["memory_total_mb"]) / 1024.0,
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
        local_probe = LocalProbeSnapshot(
            cpu_count=4,
            total_ram_gib=int(snap["mem_total_mb"]) / 1024.0,
            available_ram_gib=int(snap["mem_avail_mb"]) / 1024.0,
            c11_accel_available=False,
            c11_accel_active=False,
        )
        dec = route_workload(policy, local_probe=local_probe, machines=candidates)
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
        case_root.mkdir()
        (case_root / "pyproject.toml").write_bytes((REPO_ROOT / "pyproject.toml").read_bytes())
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
            assert host == alias
            wheel_sha256 = hashlib.sha256(local_p.read_bytes()).hexdigest()
            pushes.append(remote_p)
            return ArtifactPushResult(local_p.name, remote_p, local_p.stat().st_size, wheel_sha256, False, "rpc_bin")

        def _stale_host_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> offload_executor.RemoteExecResult:
            assert host == alias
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
                    "has_entry_point": True,
                    "python_version": "3.12.7",
                    "python_version_info": [3, 12, 7],
                }
                return offload_executor.RemoteExecResult(True, 0, json.dumps(probe_json), "")
            if "pip install --no-deps --no-index" in cmd:
                return offload_executor.RemoteExecResult(True, 0, f"/var/tmp/mindie-test/venvs/{expected_digest[:16]}/bin/python\n", "")
            assert shlex.split(cmd)[:3] == [f"/var/tmp/mindie-test/venvs/{expected_digest[:16]}/bin/python", "-I", "-c"]
            assert ep_mod in cmd and expected_digest in cmd and "yaml" in cmd and "packaging" in cmd
            smoke_json = {"ok": True, "digest": expected_digest, "version": "0.2.0"}
            return offload_executor.RemoteExecResult(True, 0, json.dumps(smoke_json), "")

        sync_receipt = offload_executor.sync_remote_package(
            pkg_name, ">=0.2.0", target_host=alias, source_root=case_root, package_version="0.2.0",
            remote_runner=_stale_host_runner, push_file_fn=_fake_push, expected_digest=expected_digest, entry_point=ep_mod,
        )
        assert sync_receipt.mode == "wheel_installed"
        assert sync_receipt.import_smoke_passed is True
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
            ["model-ceiling", "--model", bad_id, "--sku", "Ascend910B4-1", "--solve-mode", "modeling", "--dry-run", "--json"],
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
        bundle = {
            "schema_version": "mindie-calibration-bundle/1", "phase": "phase_b_sim_aligned",
            "privacy_verified": True, "artifacts": [], "generated_at_utc": ts,
            "target_stack": {"sku": sku, "framework": "vllm-ascend@0.11.0",
                             "cann": "9.1", "driver_version": "25.5.0"},
            "sim_alignment": {"covered_families": ["matmul"], "baseline_fallback_families": ["fia"],
                              "overlay_refs": {}},
        }
        bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
        return json.dumps(bundle)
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
        assert wf_cli.main(["model-ceiling", "--model", str(ckpt), "--sku", s["sku"], "--solve-mode", "modeling", "--dry-run", "--json"], stdout=out, stderr=io.StringIO()) == 0
        assert json.loads(out.getvalue())["payload"]["ephemeral_dry_run"] is True
        c_ov = validate_calibration_overlay(None, skus=(s["sku"],), auto_calibration=True)[s["sku"]]
        assert c_ov["auto_discovered"] is True
        assert Path(c_ov["bundle_path"]).resolve() == target.resolve()
        advisor = build_model_advisor_campaign_spec(model=ckpt, sku=s["sku"])
        assert advisor.metadata["auto_discovered_calibration"] is True
        assert Path(advisor.metadata["calibration_bundle"]).resolve() == target.resolve()
    for_all(_gen, _check, examples=12, name="rt_p2_012_calibration_autodiscovery_flat_and_nested", shrink=_no_shrink)
