# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate shipped A3 summaries and reproduce the sweep on leased dies."""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design import calibration_bench as bench

SOURCE = Path(bench.__file__).resolve()
OVERLAY = SOURCE.parent / "_data/calibration_overlays/Ascend910_9362.json"


@pytest.mark.live_npu
@pytest.mark.case_timeout(58)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an exclusive lease")
def test_calibration_live_npu(tmp_path: Path) -> None:
    """Run real HCCL, event, multistream, sparse-read and ragged GMM probes."""
    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert all(i.isdecimal() for i in visible) and len(set(visible)) == len(visible)
    count = 4 if len(visible) >= 4 else min(2, len(visible))
    devices = list(map(int, visible[:count]))
    outcome = run_owned(
        ProcessSpec(
            (
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={count}",
                str(SOURCE),
                str(tmp_path),
            ),
            Deadline.from_timeout(52),
            cwd=tmp_path,
            env_overrides=(
                ("ASCEND_RT_VISIBLE_DEVICES", ",".join(visible[:count])),
                ("TMPDIR", str(tmp_path)),
                ("OMP_NUM_THREADS", "1"),
            ),
        )
    )
    log = outcome.stdout + outcome.stderr
    (tmp_path / "worker.log").write_bytes(log)
    assert not outcome.timed_out and outcome.exit_code == 0, log.decode(errors="replace")
    records = [json.loads((tmp_path / f"{rank}.json").read_bytes()) for rank in range(count)]
    assert len({r["sku"] for r in records}) == 1
    for rank, record in enumerate(records):
        assert record["devices"] == devices
        assert record["cann_version"] and record["torch_npu_version"]
        samples = record["samples_ns"]
        for values in samples.values():
            assert len(values) == 32 and min(values) > 0
            assert all(math.isfinite(v) for v in values)
        for peers in {1: (), 2: ("01",), 4: ("01", "02", "0123")}[count]:
            if str(rank) in peers:
                for size in bench.MESSAGES:
                    assert f"{peers}/ar/{size}" in samples
                    if size >= 4096:
                        assert f"{peers}/aa/{size}" in samples
    local = records[0]["samples_ns"]
    assert {
        "copy",
        "cube",
        "vector_solo",
        "cube_solo",
        "cube_both",
        "vector_both",
        "host",
        "burst",
    } <= local.keys()
    assert all(f"{op}/{m}" in local for op in ("cast", "sum") for m in (128, 4096))
    assert all(f"g/{row}/{stride}" in local for row in bench.ROWS for stride in (1, 2, 8, 16))
    for groups in bench.GROUPS:
        base = 4096 // groups
        assert all(f"mm/{groups}/{d}" in local for d in (0, base // 2 + 1, base - 1))
    print(f"Verified {count} ranks on {records[0]['sku']} in {outcome.elapsed_ms / 1000:.2f}s")


def test_overlay_contract_and_budget() -> None:
    assert SOURCE.stat().st_size <= 12 * 1024
    assert OVERLAY.stat().st_size <= 10 * 1024
    doc = json.loads(OVERLAY.read_bytes())
    assert doc["schema"] == "mindie-calibration-overlay/1"
    assert doc["sku"] == OVERLAY.stem
    assert datetime.fromisoformat(doc["captured_utc"]).tzinfo == UTC
    env = doc["provenance"]
    assert all(env[k] for k in ("host_alias", "container", "cann_version", "torch_npu_version"))
    for k in ("raw_samples_sha256", "lease_receipt_sha256"):
        assert len(env[k]) == 64 and int(env[k], 16) > 0
    supplements = doc["supplemental_metrics"]
    assert "cast_bytes_per_s_per_aiv" in supplements["P09_vec_reduce_cast"]
    assert {"host_submit_burst_ns", "issue_interval_ns"} <= supplements["P15_rts_stars"].keys()
    assert env["device_count_leased"] == 4
    startup = supplements["P18_hccl_collective_band"]
    assert startup["startup_ns"] == startup["d2d_intra_package.startup_ns"]
    for mode, link in (("package", "SIO"), ("node", "HCCS_SW"), ("node.ranks4", "SIO+HCCS_SW")):
        assert link in startup[f"d2d_intra_{mode}.startup_ns"]["notes"]
    coupled = doc["coupled_primitives"]
    gather = coupled["P21_strided_sparse_gather_hbm"]
    assert gather["baseline_contiguous_p50"] > 0
    assert {(r["row_bytes"], r["stride_bytes"]) for r in gather["regimes"]} == {
        (w, w * step) for w in bench.ROWS for step in (2, 8)
    }
    for row in gather["regimes"]:
        assert row["selected_rows"] * row["row_bytes"] == bench.SIZE
        assert row["selected_rows"] * row["stride_bytes"] <= row["pool_rows"] * row["row_bytes"]
        assert 0 < row["retention_per_mille_p05"] <= row["retention_per_mille_p50"]
    contention = coupled["P22_multistream_pipe_contention"]["regimes"]
    assert {tuple(r["concurrent_pipes"]) for r in contention} == {
        ("cube", "vector"),
        ("cube", "cube"),
    }
    for row in contention:
        assert 0 < row["solo_max_ns_p50"] < row["solo_sum_ns_p50"]
        assert (
            0
            < row["concurrent_wall_ns_p05"]
            <= row["concurrent_wall_ns_p50"]
            <= row["concurrent_wall_ns_p95"]
        )
        assert 0 < row["slowdown_vs_max_per_mille_p50"] <= row["slowdown_vs_max_per_mille_p95"]
        assert row["n_samples"] == 32 and row["cv_pct"] >= 0
    comm = coupled["P23_hccl_message_size_regime"]["regimes"]
    for peers, link in (("01", "SIO"), ("02", "HCCS_SW"), ("0123", "SIO+HCCS_SW")):
        for op in ("all_reduce", "all_to_all"):
            by_size = {r["message_bytes"]: r for r in comm if r["op"] == op and r["peers"] == peers}
            assert {4096, 64 << 20} <= by_size.keys()
            for size, r in by_size.items():
                assert r["ranks"] == len(peers) and r["link"] == link
                assert r["bytes_per_s_p50"] == pytest.approx(size * 1e9 / r["p50"], rel=0.01)
    ragged = coupled["P24_grouped_matmul_ragged_dispatch"]["regimes"]
    assert sorted(r["groups"] for r in ragged) == [16, 16, 32, 32, 64, 64]
    for row in ragged:
        assert sum(row["rows"]) * row["groups"] // 2 == 4096
        assert row["uniform_ns_p50"] > 0 and row["rows"][0] > row["rows"][1] > 0
        assert 0 < row["slowdown_per_mille_p50"] <= row["slowdown_per_mille_p95"]
    metrics = [v for p in supplements.values() for v in p.values()]
    for metric in metrics:
        assert metric["notes"] and metric["bound_kind"] == (
            "latency_lower" if metric["unit"] == "ns" else "rate_upper"
        )
        assert metric["trimmed_mean"] > 0
    for row in metrics + gather["regimes"] + comm + ragged:
        assert row["n_samples"] == 32 and 0 <= row["cv_pct"] < math.inf
        assert 0 < row["p05"] <= row["p50"] <= row["p95"] <= row["p99"] < math.inf
        assert "certified_upper_capacity" not in row


@pytest.mark.parametrize("invalid", [0, -1, math.nan, math.inf, -math.inf])
def test_corrupt_sample_rejected(invalid: float) -> None:
    with pytest.raises(ValueError):
        bench.distribution([invalid] * 32)
    with pytest.raises(ValueError):
        bench.distribution([])


@pytest.mark.skipif(
    "FD_CALIBRATION_ARCHIVE" not in os.environ, reason="requires external raw capture"
)
def test_replay_clean_release() -> None:
    from mindie_agent.feature_design.api import summarize_calibration

    root = Path(os.environ["FD_CALIBRATION_ARCHIVE"])
    raw = (root / "raw_samples.json").read_bytes()
    receipt = (root / "lease-final.json").read_bytes()
    overlay = json.loads(OVERLAY.read_bytes())
    assert summarize_calibration(raw, receipt) == overlay
    data = json.loads(raw)
    samples = data["samples_ns"]
    assert overlay["provenance"]["raw_samples_sha256"] == sha256(raw).hexdigest()
    assert overlay["provenance"]["lease_receipt_sha256"] == sha256(receipt).hexdigest()
    full = json.loads((root / "full-overlay.json").read_bytes())
    assert summarize_calibration(raw, receipt, full=True) == full
    supplemental = overlay["supplemental_metrics"]
    for peers, scope in (("01", "package"), ("02", "node"), ("0123", "node.ranks4")):
        startup = supplemental["P18_hccl_collective_band"][f"d2d_intra_{scope}.startup_ns"]
        times = [max(samples[int(rank)][peers + "/ar/64"][i] for rank in peers) for i in range(32)]
        _check_band(startup, times)
        assert startup["trimmed_mean"] == pytest.approx(sum(sorted(times)[3:-3]) / 26, abs=0.0051)
    local = samples[0]
    _check_band(
        supplemental["P09_vec_reduce_cast"]["cast_bytes_per_s_per_aiv"],
        [6 * 4096**2 * 1e9 / 40 / v for v in local["cast/4096"]],
    )
    _check_band(
        supplemental["P09_vec_reduce_cast"]["vec_reduce_ops_per_s_per_aiv"],
        [4096 * 4095 * 1e9 / 40 / v for v in local["sum/4096"]],
    )
    _check_band(
        supplemental["P15_rts_stars"]["issue_interval_ns"], [v / 32 for v in local["burst"]]
    )
    _check_band(supplemental["P15_rts_stars"]["host_submit_burst_ns"], local["host"])
    coupled = full["coupled_primitives"]
    reads = coupled["P21_strided_sparse_gather_hbm"]
    assert len(reads["regimes"]) == 20
    assert reads["baseline_contiguous_p50"] == round(
        median(bench.SIZE * 1e9 / v for v in local["copy"])
    )
    for r in reads["regimes"]:
        width = r["row_bytes"]
        ns = local[f"g/{width}/{r['stride_bytes'] // width}"]
        _check_band(r, [bench.SIZE * 1e9 / v for v in ns])
        _check_ratio(r["retention_per_mille_p50"], local["copy"], ns)
    for r in coupled["P22_multistream_pipe_contention"]["regimes"]:
        op = r["concurrent_pipes"][1]
        wall = local[op + "_both"]
        pairs = list(zip(local["cube"], local[op + "_solo"], strict=True))
        assert r["solo_sum_ns_p50"] == round(median(map(sum, pairs)))
        assert r["concurrent_wall_ns_p50"] == round(median(wall))
        _check_ratio(r["slowdown_vs_max_per_mille_p50"], wall, list(map(max, pairs)))
    comm = coupled["P23_hccl_message_size_regime"]["regimes"]
    assert len(comm) == 3 * (20 + 15)
    for r in comm:
        op = "ar" if r["op"] == "all_reduce" else "aa"
        key = f"{r['peers']}/{op}/{r['message_bytes']}"
        elapsed = [max(samples[int(rank)][key][i] for rank in r["peers"]) for i in range(32)]
        _check_band(r, elapsed)
        assert r["bytes_per_s_p50"] == round(median(r["message_bytes"] * 1e9 / v for v in elapsed))
    for r in coupled["P24_grouped_matmul_ragged_dispatch"]["regimes"]:
        g = r["groups"]
        control = local[f"mm/{g}/0"]
        target = local[f"mm/{g}/{r['rows'][0] - 4096 // g}"]
        _check_band(r, target)
        assert r["uniform_ns_p50"] == round(median(control))
        _check_ratio(r["slowdown_per_mille_p50"], target, control)
    status = json.loads(receipt)
    for k, v in [
        ("reason", "release_observed_busy"),
        ("state", "active"),
        ("mode", "shared"),
        ("fence_token", 0),
        ("allowed_phy_ids", []),
        ("lease_id", ""),
    ]:
        modified = json.loads(receipt)
        modified["leases"][0][k] = v
        with pytest.raises(ValueError, match="lease"):
            summarize_calibration(raw, json.dumps(modified).encode())
    assert status["leases"][0]["mode"] == "exclusive"

    data["samples_ns"][0]["copy"].pop()
    with pytest.raises(ValueError, match="sample"):
        summarize_calibration(json.dumps(data).encode(), receipt)


def _check_band(row: dict[str, float], values: list[float]) -> None:
    # Recompute independently of statistics.quantiles and the production CV helper.
    xs = sorted(values)
    assert len(xs) == row["n_samples"] == 32
    for pct in (5, 50, 95, 99):
        i, remainder = divmod(31 * pct, 100)
        estimate = xs[i] + (xs[i + 1] - xs[i]) * remainder / 100
        assert abs(row[f"p{pct:02}"] - estimate) <= 0.5001
    mean = sum(xs) / 32
    cv = 100 * math.sqrt(sum((x - mean) ** 2 for x in xs) / 32) / mean
    assert row["cv_pct"] == pytest.approx(cv, abs=0.00051)


def _check_ratio(observed: int, numerator: list[float], denominator: list[float]) -> None:
    assert observed == round(
        median(1000 * x / y for x, y in zip(numerator, denominator, strict=True))
    )
