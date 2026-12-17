# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise measured overlay statistics and a leased Ascend timing path."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import stdev
from typing import cast

import pytest
from mindie_agent.feature_design.api import verify_cross_gen_calibration
from mindie_agent.feature_design.cross_gen_bench import OVERLAYS, P21, P22, P23, P24, summarize

from .cases import A5, Record, obj, records

ARCHIVE = os.environ.get("MINDIE_CALIBRATION_EVIDENCE")
TABLE = OVERLAYS / f"{A5}.json"
MODES = {"bf16", "int8", "fp8_e4m3", "mxfp8", "mxfp4"}


def _table() -> Record:
    return obj(json.loads(TABLE.read_bytes()))


def _rows(key: str, unit: str) -> list[Record]:
    primitive = obj(obj(_table()["coupled_primitives"])[key])
    assert primitive["unit"] == unit
    rows = records(primitive["regimes"])
    for r in rows:
        assert r["n_samples"] == 64 and _value(r["cv_pct"]) >= 0
        if key != P22:
            quantiles = [_value(r[p]) for p in ("p05", "p50", "p95", "p99")]
            assert min(quantiles) > 0 and quantiles == sorted(quantiles)
    return rows


def _value(v: object) -> float:
    assert isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
    return v


def test_overlay_provenance_and_supplemental_distributions() -> None:
    table = _table()
    assert 0 < TABLE.stat().st_size <= 10 * 1024
    assert table["schema"] == "mindie-calibration-overlay/1" and table["sku"] == A5
    assert datetime.fromisoformat(str(table["captured_utc"])).tzinfo == UTC
    provenance = obj(table["provenance"])
    assert provenance["device_count_leased"] == 2
    for k in ("host_alias", "container", "cann_version", "torch_npu_version"):
        assert isinstance(provenance[k], str) and provenance[k]
    for k in ("raw_samples_sha256", "lease_receipt_sha256"):
        assert len(bytes.fromhex(str(provenance[k]))) == 32
    assert set(obj(table["coupled_primitives"])) == {P21, P22, P23, P24}
    supplement = obj(table["supplemental_metrics"])
    assert set(obj(supplement["P06_mmad"])) == MODES
    for metrics in supplement.values():
        for metric in obj(metrics).values():
            band = obj(metric)
            assert band["n_samples"] == 64 and band["notes"]
            assert (band["bound_kind"], band["unit"]) in {
                ("latency_lower", "ns"),
                ("rate_upper", "bytes_per_s"),
                ("rate_upper", "ops_per_s"),
            }
            q = [_value(band[k]) for k in ("p05", "p50", "p95", "p99")]
            assert 0 < q[0] <= _value(band["trimmed_mean"]) <= q[-1] and q == sorted(q)
            assert _value(band["cv_pct"]) >= 0
            assert "certified_upper_capacity" not in band


def test_gather_matches_contiguous_payload_control() -> None:
    t = _table()
    baseline = _value(obj(obj(t["coupled_primitives"])[P21])["baseline_contiguous_p50"])
    copy = obj(obj(obj(t["supplemental_metrics"])["P01_datacopy"])["hbm_read_bytes_per_s"])
    assert baseline == copy["p50"]
    rows = _rows(P21, "bytes_per_s")
    assert {(r["row_bytes"], r["selected_rows"], r["pool_rows"]) for r in rows} == {
        (w, n, p) for w in (128, 256, 512, 2048) for n, p in ((512, 32768), (2048, 131072))
    }
    for r in rows:
        for q in ("p05", "p50"):
            assert r[f"retention_per_mille_{q}"] == round(1000 * _value(r[q]) / baseline)


def test_pipe_controls_cover_both_trace_shapes_and_async_copy() -> None:
    rows = _rows(P22, "slowdown_per_mille")
    assert {str(r["shape_tag"]).split("_")[0] for r in rows} >= {
        "48x2560x6144",
        "24x96x5120",
        "48x8192x5120",
        "4096x4096x4096",
    }
    assert {tuple(cast(list[str], r["concurrent_pipes"])) for r in rows} == {
        ("cube", "vector"),
        ("cube", "copy"),
    }
    for r in rows:
        assert 0 < _value(r["solo_max_ns_p50"]) <= _value(r["solo_sum_ns_p50"])
        q = [_value(r[f"concurrent_wall_ns_{p}"]) for p in ("p05", "p50", "p95")]
        assert min(q) > 0 and q == sorted(q)
        assert (
            0
            < _value(r["slowdown_vs_max_per_mille_p50"])
            <= _value(r["slowdown_vs_max_per_mille_p95"])
        )


def test_allreduce_curve_and_startup_share_rank_reduction() -> None:
    rows = _rows(P23, "ns_and_bytes_per_s")
    sizes = [_value(r["message_bytes"]) for r in rows]
    assert sizes == sorted(set(sizes)) and sizes[0] == 64 and sizes[-1] == 64 << 20
    assert {4096, 65536, 245760, 491520, 983040, 1048576, 16777216} <= set(sizes)
    startup = obj(
        obj(obj(_table()["supplemental_metrics"])["P18_hccl_collective_band"])["startup_ns"]
    )
    for field in ("n_samples", "p05", "p50", "p95", "p99", "cv_pct"):
        assert rows[0][field] == startup[field]
    for r in rows:
        estimate = _value(r["message_bytes"]) * 1e9 / _value(r["p50"])
        assert math.isclose(estimate, _value(r["bytes_per_s_p50"]), rel_tol=1e-4)


def test_grouped_matmul_compares_equal_work_across_dtypes() -> None:
    rows = _rows(P24, "ns")
    assert {r["dtype"] for r in rows} == MODES
    for r in rows:
        groups = cast(list[int], r["group_rows"])
        assert len(set(groups)) > 1 and len(groups) == 8 and sum(groups) == 1024
        assert r["mnk"] == [sum(groups), 1536, 5120]
        assert _value(r["uniform_ns_p50"]) > 0
        assert 0 < _value(r["slowdown_per_mille_p50"]) <= _value(r["slowdown_per_mille_p95"])


def test_inclusive_percentiles_trim_and_sample_cv() -> None:
    x = [*range(1, 40), 1000]
    s = summarize(x[::-1])
    assert [s[k] for k in ("p05", "p50", "p95", "p99")] == [2.95, 20.5, 38.05, 625.21]
    assert s["trimmed_mean"] == 20.5
    assert s["cv_pct"] == round(stdev(x) * 100 * len(x) / sum(x), 3)
    with pytest.raises(ValueError):
        summarize(x[:31])


@pytest.mark.parametrize("bad", [True, 0, -1, math.inf, math.nan])
def test_rejects_invalid_observations(bad: float) -> None:
    with pytest.raises(ValueError):
        summarize([1.0] * 63 + [bad])


@pytest.mark.archive_integration
@pytest.mark.skipif(not ARCHIVE, reason="set MINDIE_CALIBRATION_EVIDENCE to the capture directory")
def test_replay_original_evidence_and_reject_corruption(tmp_path: Path) -> None:
    assert ARCHIVE
    path = Path(ARCHIVE)
    assert verify_cross_gen_calibration(path) == A5
    provenance = obj(_table()["provenance"])
    for name, key in (
        ("samples.json", "raw_samples_sha256"),
        ("receipt.json", "lease_receipt_sha256"),
    ):
        assert sha256((path / name).read_bytes()).hexdigest() == provenance[key]
    for name in ("samples.json", "receipt.json", "release.json", "measure.py", "worker.out"):
        (tmp_path / name).write_bytes((path / name).read_bytes())
    for name, before, after, reason in (
        ("receipt.json", b"released_clean", b"release_observed_busy", "lease"),
        ("release.json", b'"resources_released": true', b'"resources_released": false', "lease"),
        ("samples.json", b'"rank":1', b'"rank":0', "sample interval"),
        ("measure.py", b"import datetime", b"import datetime ", "worker"),
        ("worker.out", b"SAMPLES ", b"PARTIAL ", "worker"),
        ("samples.json", b"\n", b" \n", "overlay mismatch"),
    ):
        target = tmp_path / name
        original = target.read_bytes()
        assert before in original
        target.write_bytes(original.replace(before, after, 1))
        with pytest.raises(ValueError, match=reason):
            verify_cross_gen_calibration(tmp_path)
        target.write_bytes(original)


@pytest.mark.live_npu
@pytest.mark.case_timeout(80)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="needs an assigned Ascend die")
def test_live_gather_event_distribution() -> None:
    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert all(i.isdecimal() for i in visible) and len(set(visible)) == len(visible)
    torch = import_module("torch")
    npu = import_module("torch_npu").npu
    npu.set_device(0)
    assert npu.device_count() == len(visible)
    rows, selected, cols = 32768, 2048, 256
    x = torch.arange(rows, dtype=torch.int32).remainder(127).to(torch.bfloat16)
    pool = x[:, None].expand(-1, cols).contiguous().to("npu")
    ids = torch.arange(0, rows, rows // selected, dtype=torch.int64, device="npu")
    for _ in range(8):
        torch.index_select(pool, 0, ids)
    npu.synchronize()
    events = [npu.Event(enable_timing=True) for _ in range(33)]
    events[0].record()
    for end in events[1:]:
        out = torch.index_select(pool, 0, ids)
        end.record()
    npu.synchronize()
    assert torch.equal(out[:, 0].cpu(), x[:: rows // selected])
    elapsed = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
    stats = summarize([selected * cols * 2 * 1000 / ms for ms in elapsed])
    assert stats["n_samples"] == 32
    assert 0 < stats["p05"] <= stats["p50"] <= stats["p95"] <= stats["p99"]
