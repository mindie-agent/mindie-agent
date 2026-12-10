# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fabric probe placements, AllToAllV splits, device timing and (h, f) fits.

[Role]
  Verify the declared ``a3_superpod`` 2x2/2x4 and A2 ``HCCS_8P_RING``
  placements, ``[0, d]`` rail-pair controls, unequal AllToAllV split matrices
  (uniform and skewed circulant, including non-power-of-two 6P/7P groups),
  ``LOCAL_RANK``-first binding, the stream-blocker/event timing helpers and the
  clean affine ``(h, f)`` route fit.

[Invariants]
  * Live tests execute the emitted script on Ascend NPU streams and HCCL ranks.
  * Split matrices conserve elements and satisfy ``recv_r[s] = send_s[r]``.

[Timeouts & Locks]
  CPU plan checks and bounded live probe subprocesses.

[Side-Effect Policy]
  Writes only pytest ``tmp_path`` files.
"""

from __future__ import annotations

import ast
import json
import os
import time
from textwrap import dedent

import pytest
from fabric_probe_harness import run_ranks, run_torchrun
from mindie_agent.cli import main
from mindie_agent.profiler.bench import fabric_probe as probe
from mindie_agent.profiler.bench.fabric_probe_fit import fit_calibrated_fabric_profile
from mindie_agent.profiler.sources.events import ProfilerUsageError
from temp_workspaces import release_temp_workspace


def _script_namespace(plan):
    script = probe.emit_fabric_probe_script(plan)["script"]
    namespace: dict[str, object] = {"__name__": "fabric_probe_contract"}
    exec(compile(script, "<probe>", "exec"), namespace)
    return namespace


@pytest.mark.parametrize(("first", "second"), [("--script", "--output"), ("--plan", "--emit-bench-plan")])
def test_fabric_probe_rejects_colliding_destinations(tmp_path, capsys, first, second):
    output = tmp_path / "export"
    assert main(["profiler", "fabric-probe", "--world-size", "2", "--dry-run", "--json",
                 first, str(output), second, str(output)]) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["error_code"] == "INVALID_ARGUMENTS"
    assert receipt["submission"] == "not_sent"
    assert "destinations must be distinct" in receipt["message"]
    assert not output.exists()


@pytest.mark.parametrize(("dimensions", "field"), [
    (("--world-size", "0"), "world_size"),
    (("--world-size", "2", "--ranks-per-node", "0"), "ranks_per_node"),
])
def test_fabric_probe_rejects_zero_placement_dimensions(tmp_path, capsys, dimensions, field):
    output = tmp_path / "plan.json"
    assert main(["profiler", "fabric-probe", *dimensions, "--dry-run", "--json", "--plan", str(output)]) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["error_code"] == "INVALID_ARGUMENTS"
    assert receipt["submission"] == "not_sent"
    assert receipt["message"].startswith(f"{field} must be an integer")
    assert not output.exists()


def test_placement_presets_cover_sio_hccs_sw_ring_and_superpod():
    expected = {
        "sio_pair": (2, 2, {"intra_package_sio"}),
        "hccs_sw_2rail": (4, 4, {"intra_node_hccs"}),
        "hccs_sw_4rail": (8, 8, {"intra_node_hccs_sw4"}),
        "a2_hccs_8p_mesh": (8, 8, {"a2_hccs_mesh_2p", "a2_hccs_mesh_4p",
                                   "a2_hccs_mesh_6p", "a2_hccs_mesh_7p",
                                   "a2_hccs_mesh_8p"}),
        "a2_hccs_8p_ring": (8, 8, {"intra_node_ring_2p", "intra_node_ring_4p",
                                   "intra_node_ring_6p", "intra_node_ring_7p"}),
        "a3_superpod_2x2": (4, 2, {"intra_package_sio.n0", "intra_package_sio.n1",
                                   "inter_node_superpod.rails"}),
        "a3_superpod_2x4": (8, 4, {"intra_package_sio.n0", "intra_package_sio.n1",
                                   "intra_package_sio.n2", "intra_package_sio.n3",
                                   "inter_node_superpod_2x4.rails"}),
    }
    assert set(probe.PLACEMENT_PRESETS) == set(expected)
    for name, (world, per_node, tiers) in expected.items():
        plan = probe.build_fabric_probe_plan(placement=name, sizes=[4096],
                                             ops=["all_reduce"], warmup=1,
                                             iterations=2)
        probe.validate_plan(plan)
        assert plan["world_size"] == world
        assert plan["ranks_per_node"] == per_node
        assert {tier["tier"] for tier in plan["tiers"]} == tiers
        assert plan["placement"] == name
        assert plan["placement_preset"]["declared"] is True
        assert plan["physical_verification"] is False
        if name in {"a2_hccs_8p_mesh", "a2_hccs_8p_ring"}:
            assert plan["dies_per_package"] == 1


def test_a2_hccs_8p_mesh_uses_zero_hop_per_pair_direct_mesh_and_ring_alias():
    plan = probe.build_fabric_probe_plan(
        placement="a2_hccs_8p_mesh",
        sizes=[4096],
        ops=["all_to_all_v"],
        warmup=1,
        iterations=2,
    )
    routes = {
        tier["tier"]: (tier["hops"], tier["rails"], tier.get("channel_semantics"), len(tier["ranks"]))
        for tier in plan["tiers"]
    }
    assert routes == {
        "a2_hccs_mesh_2p": (0, 1, "per_pair", 2),
        "a2_hccs_mesh_4p": (0, 3, "per_pair", 4),
        "a2_hccs_mesh_6p": (0, 5, "per_pair", 6),
        "a2_hccs_mesh_7p": (0, 6, "per_pair", 7),
        "a2_hccs_mesh_8p": (0, 7, "per_pair", 8),
    }
    assert probe.PLACEMENT_PRESETS["a2_hccs_8p_ring"]["legacy_alias_for"] == "a2_hccs_8p_mesh"


def test_a3_superpod_2x4_has_d0_rail_pair_controls():
    plan = probe.build_fabric_probe_plan(placement="a3_superpod_2x4", sizes=[4096],
                                         ops=["send_recv"], warmup=1, iterations=2)
    rail = plan["rail_pairs"]["inter_node_superpod_2x4.rails"]
    assert rail == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert plan["pairwise"]["pairs_by_tier"]["inter_node_superpod_2x4.rails"] == rail
    tier = next(tier for tier in plan["tiers"]
                if tier["tier"] == "inter_node_superpod_2x4.rails")
    assert tier["route"] == "inter_node_superpod_2x4"
    assert (tier["hops"], tier["rails"]) == (1, 4)


def test_a3_superpod_2x2_pairs_each_local_die_with_its_remote_peer():
    plan = probe.build_fabric_probe_plan(placement="a3_superpod_2x2", sizes=[4096],
                                         ops=["send_recv"], warmup=1, iterations=2)
    assert plan["rail_pairs"]["inter_node_superpod.rails"] == [[0, 2], [1, 3]]


def test_ring_placements_use_hop_counts_and_non_power_of_two_subsets():
    plan = probe.build_fabric_probe_plan(placement="a2_hccs_8p_ring", sizes=[4096],
                                         ops=["all_to_all_v"], warmup=1,
                                         iterations=2)
    routes = {tier["tier"]: (tier["hops"], tier["rails"], tier["ranks"])
              for tier in plan["tiers"]}
    assert routes["intra_node_ring_2p"][:2] == (1, 2)
    assert routes["intra_node_ring_4p"][:2] == (3, 2)
    assert routes["intra_node_ring_6p"][0] == 5
    assert routes["intra_node_ring_6p"][2] == [0, 1, 2, 3, 5, 6]
    assert len(routes["intra_node_ring_6p"][2]) == 6  # 6P is not a power of two
    assert routes["intra_node_ring_7p"][:2] == (6, 2)
    assert routes["intra_node_ring_7p"][2] == [0, 1, 2, 3, 5, 6, 7]


def test_topology_route_metadata_is_validated_against_its_label():
    topology = {"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1],
                           "hops": 2, "rails": 4}]}
    plan = probe.build_fabric_probe_plan(world_size=2, topology=topology,
                                         sizes=[4096], ops=["all_reduce"],
                                         warmup=1, iterations=2)
    assert plan["routes"]["intra_node_hccs"]["route_label"] == "intra_node_hccs(h=2,f=4)"
    assert plan["physical_verification"] is True
    tampered = json.loads(json.dumps(plan))
    tampered["routes"]["intra_node_hccs"]["hops"] = 0
    with pytest.raises(ProfilerUsageError, match="routes disagree"):
        probe.validate_plan(tampered)


def test_unknown_placement_and_unknown_tier_are_refused():
    with pytest.raises(ProfilerUsageError, match="unknown placement preset"):
        probe.build_fabric_probe_plan(placement="a5_pod")
    with pytest.raises(ProfilerUsageError, match="unknown topology tier"):
        probe.build_fabric_probe_plan(world_size=2, topology={
            "tiers": [{"tier": "nonsense", "ranks": [0, 1]}]})


def test_all_to_all_v_is_admitted_with_both_split_styles():
    plan = probe.build_fabric_probe_plan(
        world_size=8, ranks_per_node=8, sizes=[4096, 1 << 20],
        ops=[probe.ALL_TO_ALL_V], warmup=1, iterations=2)
    probe.validate_plan(plan)
    assert plan["all_to_all_v"]["styles"] == ["uniform", "skew_circulant"]
    assert plan["all_to_all_v"]["recv_equals_send_transpose"] is True
    for item in plan["admitted"]:
        assert item["op"] == probe.ALL_TO_ALL_V
        assert item["split_styles"] == ["uniform", "skew_circulant"]
        assert item["timing_modes"] == (
            ["eager", "stream_saturated"] if item["bytes"] <= 4096 else ["eager"])


@pytest.mark.parametrize("group_size", [2, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("style", ["uniform", "skew_circulant"])
def test_split_matrices_conserve_elements_and_transpose(group_size, style):
    namespace = _script_namespace(probe.build_fabric_probe_plan(
        world_size=8, ranks_per_node=8, sizes=[4096],
        ops=[probe.ALL_TO_ALL_V], warmup=1, iterations=2))
    counts = namespace["_all_to_all_v_counts"]
    total = 4096 // 4
    send_by_rank = {}
    for rank in range(group_size):
        send, recv = counts(rank, group_size, total, style)
        assert sum(send) == total == sum(recv)
        assert all(isinstance(value, int) and value >= 0 for value in send + recv)
        send_by_rank[rank] = send
    for rank in range(group_size):
        _send, recv = counts(rank, group_size, total, style)
        assert recv == [send_by_rank[source][rank] for source in range(group_size)]
    if style == "skew_circulant" and group_size >= 2:
        assert any(counts(rank, group_size, total, style)[0] !=
                   counts(rank, group_size, total, "uniform")[0]
                   for rank in range(group_size))


def test_skew_moves_half_of_one_peer_allotment():
    namespace = _script_namespace(probe.build_fabric_probe_plan(
        world_size=8, ranks_per_node=8, sizes=[4096], ops=[probe.ALL_TO_ALL_V],
        warmup=1, iterations=2))
    uniform = namespace["_all_to_all_v_send"](0, 4, 100, "uniform")
    skewed = namespace["_all_to_all_v_send"](0, 4, 100, "skew_circulant")
    assert uniform == [25, 25, 25, 25]
    assert skewed[1] == 13 and skewed[2] == 37
    assert sum(skewed) == 100


def _has_two_visible_dies() -> bool:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    return len([tok for tok in raw.split(",") if tok.strip()]) >= 2


_TWO_DIES = pytest.mark.skipif(
    not _has_two_visible_dies(),
    reason="HCCL rank tests require >= 2 visible Ascend NPU dies in ASCEND_RT_VISIBLE_DEVICES",
)


@pytest.fixture
def live_torch():
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    visible_live_phy_ids(min_count=1)
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    torch.npu.set_device(0)
    yield torch
    torch.npu.synchronize()


def _two_rank_plan(**kwargs):
    return probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096], ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2, **kwargs,
    )


def test_emitted_script_places_local_rank_bind_before_collectives():
    plan = _two_rank_plan()
    tree = ast.parse(probe.emit_fabric_probe_script(plan)["script"])
    main_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    attributes = [node for node in ast.walk(main_fn) if isinstance(node, ast.Attribute)]
    assert "device_count" not in {node.attr for node in attributes}
    bind = next(node for node in ast.walk(main_fn) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "set_device")
    init = next(node for node in attributes if node.attr == "init_process_group")
    assert bind.lineno < init.lineno
    assert len(bind.args) == 1
    assert isinstance(bind.args[0], ast.Name)
    assert bind.args[0].id == "local_rank"


@pytest.mark.live_npu
@_TWO_DIES
def test_script_never_probes_device_count_and_binds_local_rank_first():
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    dies = visible_live_phy_ids(min_count=2)[:2]
    plan = _two_rank_plan(allowed_phy_ids=list(dies), duration_s=40)
    run, results, workspace = run_ranks(plan, live=True, timeout=70)
    try:
        assert run.errors == {}
        assert sorted(results) == [0, 1]
        rank_records = [records[0] for _, records in results.values()]
        assert len({record["run_id"] for record in rank_records}) == 1
        for rank, (code, records) in results.items():
            assert code == 0, records
            header = records[0]
            assert header["rank"] == rank
            assert header["local_rank"] == rank
            assert header["physical_die"] == {"physical_id": dies[rank], "allowed": True}
            assert any(x.get("op") == "all_reduce" and x.get("validated") for x in records[1:])
    finally:
        release_temp_workspace(workspace)


def test_physical_die_allowlist_is_fail_closed_in_the_script(monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "12,13")
    namespace = _script_namespace(_two_rank_plan(allowed_phy_ids=[12, 13]))
    check = namespace["_check_physical_die"]
    with pytest.raises(namespace["ProfilerUsageError"], match="outside the allowed physical ids"):
        check(2, [12, 13])
    assert check(0, None) == {"physical_id": None, "allowed": None}


def test_host_timer_fallback_without_events(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch = pytest.importorskip("torch")
    namespace = _script_namespace(_two_rank_plan())
    timer = namespace["_new_timer"](torch)
    assert timer["mode"] == "host_fallback"
    host_begin, timed = namespace["_begin"](timer, True)
    torch.arange(32, device="cpu").sum().item()
    sample = namespace["_finish"](timer, host_begin, timed, True)
    assert timed is False
    assert sample["timing_mode"] == "host_fallback"
    assert sample["duration_us"] > 0.0
    assert sample["enqueue_us"] is None
    assert sample["qualified"] is None


def _calibrated_device_timer(torch, namespace):
    timer = namespace["_new_timer"](torch)
    assert timer["mode"] == "device_event"
    # Warm the actual blocker before measuring its single-operation device time.
    namespace["_calibrate_blocker"](torch, timer)
    return namespace["_calibrate_blocker"](torch, timer)


@pytest.mark.live_npu
def test_device_timer_blocks_the_measured_stream_and_qualifies_enqueue(live_torch):
    torch = live_torch
    namespace = _script_namespace(_two_rank_plan())
    timer = _calibrated_device_timer(torch, namespace)
    receipt = namespace["_blocker_receipt"](timer)
    assert receipt["unit_ms"] > 0
    assert receipt["repeats"] > 0
    assert receipt["calibrated"] is True
    assert receipt["estimated_ms"] == pytest.approx(receipt["unit_ms"] * receipt["repeats"])
    assert receipt["estimated_ms"] == pytest.approx(probe.BLOCKER_TARGET_MS, rel=0.05)
    assert receipt["target_ms"] == probe.BLOCKER_TARGET_MS

    data = torch.zeros(65536, dtype=torch.float32, device="npu")
    data.add_(1)
    torch.npu.synchronize()
    begin, timed = namespace["_begin"](timer, True)
    data.add_(1)
    sample = namespace["_finish"](timer, begin, timed, True, receipt["estimated_ms"])
    assert timed is True
    assert timer["_blocker_blocked"] is True
    assert sample["timing_mode"] == "stream_saturated"
    assert sample["duration_us"] > 0.0
    assert sample["qualified"] is True, sample
    assert torch.all(data == 2).item()


@pytest.mark.live_npu
def test_device_timer_disqualifies_when_host_enqueue_exceeds_the_blocker(live_torch):
    namespace = _script_namespace(_two_rank_plan())
    timer = _calibrated_device_timer(live_torch, namespace)
    ms = namespace["_blocker_receipt"](timer)["estimated_ms"]
    assert timer["calibrated"] is True
    begin, timed = namespace["_begin"](timer, True)
    time.sleep(max(0.05, 2 * ms / 1000))
    sample = namespace["_finish"](timer, begin, timed, True, ms)
    assert sample["enqueue_us"] > ms * 1000
    assert sample["qualified"] is False
    assert sample["underrun"] is True
    assert sample["timing_mode"] == "stream_saturated"


def test_plan_rejects_admitted_items_with_unknown_timing_modes():
    plan = probe.build_fabric_probe_plan(world_size=2, ranks_per_node=2,
                                         sizes=[4096], ops=["all_reduce"],
                                         topology={"tiers": [
                                             {"tier": "intra_node_hccs",
                                              "ranks": [0, 1]}]},
                                         warmup=1, iterations=2)
    tampered = json.loads(json.dumps(plan))
    tampered["admitted"][0]["timing_modes"] = ["turbo"]
    with pytest.raises(ProfilerUsageError, match="unknown timing mode"):
        probe.validate_plan(tampered)


def test_plan_rejects_more_ops_than_supported():
    plan = probe.build_fabric_probe_plan(world_size=2, ranks_per_node=2,
                                         sizes=[4096], ops=["all_reduce"],
                                         topology={"tiers": [
                                             {"tier": "intra_node_hccs",
                                              "ranks": [0, 1]}]},
                                         warmup=1, iterations=2)
    tampered = json.loads(json.dumps(plan))
    tampered["ops"] = ["all_reduce"] * 7
    with pytest.raises(ProfilerUsageError):
        probe.validate_plan(tampered)


def _route_samples(tiers, *, alpha=5.0, beta=0.2, sizes=(4096, 65536, 4194304),
                   rank_offset=0.0):
    samples = []
    for tier in tiers:
        hops, rails = tier["hops"], tier["rails"]
        for size in sizes:
            for rank in tier["ranks"]:
                latency = alpha * (1 + hops) + beta * size / 1000.0 / rails
                samples.append({
                    "tier": tier["tier"], "op": "all_reduce", "bytes": size,
                    "latency_us": latency + rank_offset * rank,
                    "group_size": len(tier["ranks"]),
                    "group_ranks": list(tier["ranks"]), "rank": rank,
                    "validated": True, "protocol": tier["protocol"],
                    "repeat_index": 0, "timing_mode": "eager"})
    return samples


def test_route_model_recovers_alpha_and_per_rail_bandwidth():
    plan = probe.build_fabric_probe_plan(
        placement="a3_superpod_2x4", sizes=[4096, 65536, 4194304],
        ops=["all_reduce"], warmup=1, iterations=2)
    tiers = [tier for tier in plan["tiers"]
             if tier["route"] in {"intra_package_sio", "inter_node_superpod_2x4"}]
    profile = fit_calibrated_fabric_profile(plan, _route_samples(tiers))
    model = profile["route_models"]["all_reduce"]
    assert model["fit_quality"] == "affine_hops_rails"
    assert model["alpha_us"] == pytest.approx(5.0, rel=1e-6)
    assert model["beta_ns_per_byte"] == pytest.approx(0.2, rel=1e-6)
    assert model["bandwidth_gbps"] == pytest.approx(5.0, rel=1e-6)
    assert model["identifiable"] is True
    sio = profile["tiers"]["intra_package_sio.n0"]["operations"]["all_reduce"]
    assert sio["route"] == {"route": "intra_package_sio", "hops": 0, "rails": 1,
                            "route_label": "intra_package_sio(h=0,f=1)"}
    assert sio["route_model"]["alpha_us"] == pytest.approx(5.0, rel=1e-6)
    rails = profile["tiers"]["inter_node_superpod_2x4.rails"]["operations"][
        "all_reduce"]
    assert rails["route"]["hops"] == 1 and rails["route"]["rails"] == 4


def test_cross_rank_max_is_taken_per_repeat_and_timing_mode_is_kept_apart():
    plan = probe.build_fabric_probe_plan(world_size=2, ranks_per_node=2,
                                         sizes=[4096, 65536], ops=["all_reduce"],
                                         topology={"tiers": [
                                             {"tier": "intra_node_hccs",
                                              "ranks": [0, 1]}]},
                                         warmup=1, iterations=2)
    ranks = [0, 1]
    samples = []
    for size in (4096, 65536):
        for repeat in (0, 1):
            for rank in ranks:
                samples.append({
                    "tier": "intra_node_hccs", "op": "all_reduce", "bytes": size,
                    "latency_us": 10.0 + repeat + rank,
                    "group_size": 2, "group_ranks": ranks, "rank": rank,
                    "validated": True, "protocol": "HCCS", "repeat_index": repeat,
                    "timing_mode": "eager"})
    profile = fit_calibrated_fabric_profile(plan, samples)
    condition = profile["tiers"]["intra_node_hccs"]["operations"]["all_reduce"][
        "conditions"][0]
    assert condition["timing_mode"] == "eager"
    assert condition["cross_rank_max_of"] == 8
    assert condition["raw"]["4096"]["min_us"] == pytest.approx(11.0)
    assert condition["raw"]["4096"]["max_us"] == pytest.approx(12.0)


def test_unqualified_stream_saturation_is_rejected_not_pooled():
    plan = probe.build_fabric_probe_plan(world_size=2, ranks_per_node=2,
                                         sizes=[4096], ops=["all_reduce"],
                                         topology={"tiers": [
                                             {"tier": "intra_node_hccs",
                                              "ranks": [0, 1]}]},
                                         warmup=1, iterations=2)
    samples = []
    for size in (4096, 65536):
        for rank in (0, 1):
            samples.append({
                "tier": "intra_node_hccs", "op": "all_reduce", "bytes": size,
                "latency_us": 12.0, "group_size": 2, "group_ranks": [0, 1],
                "rank": rank, "validated": True, "protocol": "HCCS",
                "timing_mode": "stream_saturated", "saturated_qualified": False})
    profile = fit_calibrated_fabric_profile(plan, samples)
    reasons = {item["reason"] for item in profile["rejected_samples"]}
    assert "stream_saturation_unqualified" in reasons
    assert profile["status"] == "partial"


def test_route_model_is_empty_when_a_condition_has_no_points():
    plan = probe.build_fabric_probe_plan(world_size=2, ranks_per_node=2,
                                         sizes=[4096], ops=["all_reduce"],
                                         topology={"tiers": [
                                             {"tier": "intra_node_hccs",
                                              "ranks": [0, 1]}]},
                                         warmup=1, iterations=2)
    profile = fit_calibrated_fabric_profile(plan, [{
        "tier": "intra_node_hccs", "op": "all_reduce", "bytes": 4096,
        "latency_us": 12.0, "group_size": 2, "group_ranks": [0, 1], "rank": 0,
        "validated": True, "protocol": "HCCS"}])
    assert profile["tiers"]["intra_node_hccs"]["operations"]["all_reduce"][
        "route_model"]["fit_quality"] == "affine_hops_rails"


def test_plan_and_cli_carry_the_physical_die_allowlist(capsys):
    plan = probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096], ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2, allowed_phy_ids=(13, 12, 13))
    assert plan["allowed_phy_ids"] == [12, 13]
    probe.validate_plan(plan)
    tampered = json.loads(json.dumps(plan))
    tampered["allowed_phy_ids"] = [4096]
    with pytest.raises(ProfilerUsageError):
        probe.validate_plan(tampered)
    assert probe.main(["--world-size", "2", "--ranks-per-node", "2",
                       "--allowed-phy-ids", "12..15", "--duration-s", "30"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["allowed_phy_ids"] == [12, 13, 14, 15]


@pytest.mark.live_npu
@_TWO_DIES
def test_call_once_all_to_all_v_sends_unequal_splits_and_waits(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(probe.emit_fabric_probe_script(_two_rank_plan())["script"], encoding="utf-8")
    worker = tmp_path / "split_worker.py"
    worker.write_text(dedent("""
        import datetime
        import json
        import os
        import runpy
        import sys
        from pathlib import Path

        import torch
        import torch_npu
        import torch.distributed as dist

        rank = int(os.environ["RANK"])
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=35))
        try:
            namespace = runpy.run_path("probe.py")
            payload, output = namespace["_buffers"](torch, 4096, 2, "all_to_all_v", rank)
            payload.copy_(torch.arange(1024, dtype=torch.float32, device="npu") + rank * 1024)
            waits = []

            def record_wait(frame, event, result):
                if event == "return" and frame.f_code is namespace["_wait_work"].__code__:
                    work = frame.f_locals["work"]
                    waits.append({
                        "distributed_work": isinstance(work, dist.Work),
                        "waited": result,
                        "wait_bound_to_work": frame.f_locals["waiter"].__self__ is work,
                    })

            sys.setprofile(record_wait)
            try:
                finished = namespace["_call_once"](
                    torch, dist, "all_to_all_v", payload, output, dist.group.WORLD,
                    None, rank, 0, [0, 1], "skew_circulant",
                )
            finally:
                sys.setprofile(None)
            Path(f"rank-{rank}.json").write_text(json.dumps({
                "finished": finished, "waits": waits,
                "input": payload.cpu().tolist(), "output": output.cpu().tolist(),
            }), encoding="utf-8")
        finally:
            dist.destroy_process_group()
    """), encoding="utf-8")
    result = run_torchrun(worker, ranks=2, timeout=65)
    assert result.exit_code == 0, (result.stdout.decode(), result.stderr.decode())

    # Each sender retains 768 elements and sends 256 to its peer. The output
    # concatenates segments in source-rank order.
    first = json.loads((tmp_path / "rank-0.json").read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "rank-1.json").read_text(encoding="utf-8"))
    for rank, record in enumerate((first, second)):
        assert record["finished"] is True
        assert record["waits"] == [{"distributed_work": True, "waited": True, "wait_bound_to_work": True}]
        assert record["input"] == list(range(rank * 1024, (rank + 1) * 1024))
        assert len(record["output"]) == 1024
    assert first["output"] == [*range(768), *range(1024, 1280)]
    assert second["output"] == [*range(768, 1024), *range(1280, 2048)]


def test_rail_pair_rounds_are_explicit_and_sequential():
    plan = probe.build_fabric_probe_plan(
        placement="a3_superpod_2x2", sizes=[4096], ops=["send_recv"],
        warmup=1, iterations=2)
    tier = "inter_node_superpod.rails"
    assert plan["pair_rounds"][tier] == [[[0, 2]], [[0, 3]], [[0, 2], [1, 3]]]
    plan4 = probe.build_fabric_probe_plan(
        placement="a3_superpod_2x4", sizes=[4096], ops=["send_recv"],
        warmup=1, iterations=2)
    tier4 = "inter_node_superpod_2x4.rails"
    assert plan4["pair_rounds"][tier4] == [
        [[0, 4]], [[0, 5]], [[0, 6]], [[0, 7]], [[0, 4], [1, 5], [2, 6], [3, 7]]]
    rail_items = [item for item in plan4["admitted"] if item["tier"] == tier4]
    assert rail_items and all(item.get("pair_rounds") for item in rail_items)


def test_all_to_all_v_requires_element_aligned_sizes():
    with pytest.raises(ProfilerUsageError, match="multiples of"):
        probe.build_fabric_probe_plan(world_size=4, ranks_per_node=4,
                                      sizes=[4098], ops=[probe.ALL_TO_ALL_V],
                                      warmup=1, iterations=2)


def test_stream_saturated_blocker_and_split_styles_are_costed():
    eager_only = probe.build_fabric_probe_plan(
        world_size=4, ranks_per_node=4, sizes=[4096], ops=["all_reduce"],
        warmup=1, iterations=1000, timing_modes=["eager"], duration_s=60.0)
    saturated = probe.build_fabric_probe_plan(
        world_size=4, ranks_per_node=4, sizes=[4096], ops=["all_reduce"],
        warmup=1, iterations=1000, duration_s=60.0)
    assert saturated["admitted"][0]["timing_modes"] == [
        "eager", "stream_saturated"]
    assert (saturated["admission"]["estimated_s"]
            > eager_only["admission"]["estimated_s"])
    a2av = probe.build_fabric_probe_plan(
        world_size=4, ranks_per_node=4, sizes=[4096],
        ops=[probe.ALL_TO_ALL_V], warmup=1, iterations=1000,
        duration_s=60.0)
    assert a2av["admitted"][0]["split_styles"] == ["uniform", "skew_circulant"]


def test_host_fallback_samples_are_diagnostic_only_and_never_override():
    plan = probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096, 65536],
        ops=["all_reduce"], topology={"tiers": [
            {"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2)
    samples = []
    for size in (4096, 65536):
        for rank in (0, 1):
            samples.append({
                "schema": "mindie-fabric-probe-sample/3",
                "tier": "intra_node_hccs", "op": "all_reduce", "bytes": size,
                "latency_us": 12.0, "group_size": 2, "group_ranks": [0, 1],
                "rank": rank, "validated": True, "protocol": "HCCS",
                "repeat_index": 0, "timing_mode": "host_fallback",
                "device_completion_us": None, "saturated_qualified": None})
    profile = fit_calibrated_fabric_profile(plan, samples)
    assert profile["status"] == "partial"
    assert profile["usable_for_link_override"] is False
    reasons = {item["reason"] for item in profile["rejected_samples"]}
    assert "host_fallback" in reasons
    condition = profile["tiers"]["intra_node_hccs"]["operations"][
        "all_reduce"]["conditions"][0]
    assert condition["qualified"] is False
    assert condition["diagnostic_only"] is True


def test_incomplete_rank_sets_block_calibration_per_repeat():
    plan = probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096], ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2)
    samples = [
        {"schema": "mindie-fabric-probe-sample/3",
         "tier": "intra_node_hccs", "op": "all_reduce", "bytes": 4096,
         "latency_us": 12.0, "group_size": 2, "group_ranks": [0, 1],
         "rank": 0, "validated": True, "protocol": "HCCS",
         "repeat_index": 0, "timing_mode": "eager",
         "device_completion_us": 12.0, "saturated_qualified": None}]
    profile = fit_calibrated_fabric_profile(plan, samples)
    assert profile["status"] == "partial"
    assert profile["run_evidence_blocked"] is True
    reasons = {item["reason"] for item in profile["rejected_samples"]}
    assert "incomplete_rank_set" in reasons
    assert profile["usable_for_link_override"] is False


def test_per_timing_mode_fits_are_preserved_separately():
    plan = probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096, 65536],
        ops=["all_reduce"], topology={"tiers": [
            {"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2)
    samples = []
    for mode, base in (("eager", 10.0), ("stream_saturated", 20.0)):
        for size in (4096, 65536):
            for rank in (0, 1):
                samples.append({
                    "schema": "mindie-fabric-probe-sample/3",
                    "tier": "intra_node_hccs", "op": "all_reduce",
                    "bytes": size, "latency_us": base + size / 1000.0,
                    "group_size": 2, "group_ranks": [0, 1], "rank": rank,
                    "validated": True, "protocol": "HCCS", "repeat_index": 0,
                    "timing_mode": mode, "device_completion_us": base,
                    "saturated_qualified": True})
    profile = fit_calibrated_fabric_profile(plan, samples)
    operation = profile["tiers"]["intra_node_hccs"]["operations"]["all_reduce"]
    assert sorted(operation["timing_modes"]) == ["eager", "stream_saturated"]
    assert operation["timing_modes"]["eager"]["alpha_us"] == pytest.approx(
        10.0, rel=1e-6)
    assert operation["timing_modes"]["stream_saturated"][
        "alpha_us"] == pytest.approx(20.0, rel=1e-6)
    assert operation["primary_timing_mode"] == "eager"


def test_send_recv_repeats_pair_both_ranks_of_the_same_pair():
    plan = probe.build_fabric_probe_plan(
        placement="a3_superpod_2x2", sizes=[4096, 65536], ops=["send_recv"],
        warmup=1, iterations=2)
    pair = plan["rail_pairs"]["inter_node_superpod.rails"][0]
    samples = []
    for size in (4096, 65536):
        for rank, direction in ((pair[0], "send"), (pair[1], "recv")):
            samples.append({
                "schema": "mindie-fabric-probe-sample/3",
                "tier": "inter_node_superpod.rails", "op": "send_recv",
                "bytes": size, "latency_us": 15.0 + rank, "rank": rank,
                "group_size": 4, "group_ranks": [0, 1, 2, 3],
                "protocol": "HCCS", "repeat_index": 0, "direction": direction,
                "timing_mode": "eager", "device_completion_us": 15.0,
                "validated": True})
    profile = fit_calibrated_fabric_profile(plan, samples)
    reasons = {item["reason"] for item in profile["rejected_samples"]}
    assert "incomplete_rank_set" not in reasons
    conditions = profile["tiers"]["inter_node_superpod.rails"]["operations"][
        "send_recv"]["conditions"]
    assert conditions and conditions[0]["size_count"] == 2


@pytest.mark.live_npu
def test_device_timer_runs_the_blocker_on_its_private_stream(live_torch):
    torch = live_torch
    namespace = _script_namespace(_two_rank_plan())
    timer = _calibrated_device_timer(torch, namespace)
    assert timer["torch"] is torch
    assert timer["stream"] == torch.npu.current_stream()
    assert timer["blocker_stream"] != timer["stream"]
    streams = []
    actual_unit = timer["unit"]

    def measured_unit():
        streams.append(torch.npu.current_stream())
        actual_unit()

    timer["unit"] = measured_unit
    begin, timed = namespace["_begin"](timer, True)
    sample = namespace["_finish"](timer, begin, timed, True,
                                  namespace["_blocker_receipt"](timer)["estimated_ms"])
    assert timed is True
    assert streams == [timer["blocker_stream"]] * timer["repeats"]
    assert streams
    assert timer["_blocker_blocked"] is True
    assert timer["blocker_done"].query() is True
    assert torch.npu.current_stream() == timer["stream"]
    assert sample["duration_us"] >= 0


def test_default_a2_mesh_ten_second_budget_retains_affordable_combinations():
    plan = probe.build_fabric_probe_plan(placement="a2_hccs_8p_mesh", duration_s=10.0)
    probe.validate_plan(plan)
    assert plan["budget"]["within_budget"] is True
    assert plan["admission"]["admitted"] is True
    assert plan["admission"]["estimated_s"] <= plan["budget_s"]
    assert plan["admitted"]
    assert plan["run_id"]


def test_equal_all_to_all_requires_a_divisible_group_payload():
    plan = probe.build_fabric_probe_plan(
        placement="a2_hccs_8p_mesh", sizes=[4096], ops=["all_to_all"],
        warmup=1, iterations=2)
    indivisible = {(item["tier"], item["bytes"]) for item in plan["unmeasured"]
                   if item.get("reason") == "indivisible_group_payload"}
    assert indivisible == {("a2_hccs_mesh_6p", 4096),
                           ("a2_hccs_mesh_7p", 4096)}
    assert {item["tier"] for item in plan["admitted"]} == {
        "a2_hccs_mesh_2p", "a2_hccs_mesh_4p", "a2_hccs_mesh_8p"}
    namespace = _script_namespace(plan)

    with pytest.raises(namespace["ProfilerUsageError"], match="must divide group_size"):
        namespace["_buffers"](None, 4096, 6, "all_to_all", 0)


def test_run_identity_and_held_out_split_are_required_for_calibration():
    plan = probe.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096, 65536],
        ops=["all_reduce"], topology={"tiers": [
            {"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2)
    base = {
        "schema": "mindie-fabric-probe-sample/3", "tier": "intra_node_hccs",
        "op": "all_reduce", "group_size": 2, "group_ranks": [0, 1],
        "protocol": "HCCS", "repeat_index": 0, "timing_mode": "eager",
        "device_completion_us": 12.0, "validated": True,
        "saturated_qualified": None}
    split_run, heldout = [], []
    for size in (4096, 65536):
        split_run.extend([
            {**base, "bytes": size, "latency_us": 12.0, "rank": 0,
             "run_id": "run-a"},
            {**base, "bytes": size, "latency_us": 13.0, "rank": 1,
             "run_id": "run-b"}])
        for rank in (0, 1):
            heldout.append({**base, "bytes": size, "latency_us": 12.0 + rank,
                            "rank": rank, "run_id": "run-c",
                            "split": "heldout"})
    split_profile = fit_calibrated_fabric_profile(plan, split_run)
    assert split_profile["status"] == "partial"
    assert split_profile["run_evidence_blocked"] is True
    assert split_profile["usable_for_link_override"] is False
    assert "incomplete_rank_set" in {
        item["reason"] for item in split_profile["rejected_samples"]}
    heldout_profile = fit_calibrated_fabric_profile(plan, heldout)
    condition = heldout_profile["tiers"]["intra_node_hccs"]["operations"][
        "all_reduce"]["conditions"][0]
    assert heldout_profile["status"] == "partial"
    assert heldout_profile["usable_for_link_override"] is False
    assert condition["qualified"] is False
    assert condition["size_count"] == 0


def test_send_recv_direct_pair_uses_one_rail_not_the_mesh_fanout():
    plan = probe.build_fabric_probe_plan(
        placement="a2_hccs_8p_mesh", sizes=[4096, 65536, 1048576],
        ops=["send_recv"], warmup=1, iterations=2)
    tier = next(item for item in plan["tiers"]
                if item["tier"] == "a2_hccs_mesh_8p")
    assert tier["rails"] == 7
    samples = []
    for size in (4096, 65536, 1048576):
        for rank in (0, 1):
            samples.append({
                "schema": "mindie-fabric-probe-sample/3", "tier": tier["tier"],
                "op": "send_recv", "bytes": size,
                "latency_us": 3.0 + size / 50000.0, "rank": rank,
                "group_size": 8, "group_ranks": list(tier["ranks"]),
                "pair": [0, 1], "repeat_index": 0, "protocol": "HCCS",
                "timing_mode": "eager", "device_completion_us": 3.0,
                "validated": True, "split": "train"})
    profile = fit_calibrated_fabric_profile(plan, samples)
    model = profile["route_models"]["send_recv"]
    assert model["alpha_us"] == pytest.approx(3.0, rel=1e-6)
    assert model["bandwidth_gbps"] == pytest.approx(50.0, rel=1e-6)
    block = profile["tiers"]["a2_hccs_mesh_8p"]["operations"]["send_recv"]
    assert block["route_model"]["bandwidth_gbps"] == pytest.approx(
        50.0, rel=1e-6)


@pytest.mark.live_npu
def test_distinct_default_launch_run_ids_and_uncalibrated_blocker_disqualification(
    live_torch, tmp_path, monkeypatch,
):
    def local_plan():
        return probe.build_fabric_probe_plan(
            world_size=1, ranks_per_node=1, sizes=[4096], ops=["tensor_copy"],
            warmup=1, iterations=2, duration_s=20,
        )

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("MINDIE_PROBE_RUN_ID", raising=False)
    plan_a, plan_b = local_plan(), local_plan()
    assert plan_a == plan_b
    run_ids, sample_ids = [], []
    for label, plan in (("a", plan_a), ("b", plan_b)):
        namespace = _script_namespace(plan)
        output = tmp_path / label
        assert namespace["main"](["--output", str(output)]) == 0
        path, = tmp_path.glob(f"{label}.rank0.*.jsonl")
        header, *records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        run_ids.append(header["run_id"])
        sample_ids.append(next(item["sample_id"] for item in records if "sample_id" in item))
    assert run_ids[0] != run_ids[1]
    assert sample_ids[0] != sample_ids[1]

    namespace = _script_namespace(_two_rank_plan())
    timer = namespace["_new_timer"](live_torch)
    assert timer["calibrated"] is False
    begin, timed = namespace["_begin"](timer, True)
    sample = namespace["_finish"](timer, begin, timed, True, 0.0)
    assert timed is True
    assert timer["_blocker_ran"] is False
    assert sample["timing_mode"] == "stream_saturated"
    assert sample["qualified"] is False
    assert sample["underrun"] is True


def test_fabric_probe_cli_lease_receipt_injects_phy_ids_and_rejects_conflict(tmp_path, capsys):
    lease_file = tmp_path / "fabric_lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-fab-1",
                "fence_token": 21,
                "coordination_epoch": "epoch-fab",
                "allowed_phy_ids": [2, 3],
                "ascend_rt_visible_devices": "2,3",
            }
        ),
        encoding="utf-8",
    )
    assert probe.main(["--world-size", "2", "--ranks-per-node", "2", "--lease-file", str(lease_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["allowed_phy_ids"] == [2, 3]
    assert payload["lease"]["lease_id"] == "lease-fab-1"
    assert probe.main(["--world-size", "2", "--lease-file", str(lease_file), "--allowed-phy-ids", "0,1"]) == 2
    capsys.readouterr()
