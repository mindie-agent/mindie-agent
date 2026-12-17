# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay Track 4B device events offline. Sample distributions are not certified bounds."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median, quantiles, stdev
from typing import cast


def summarize(samples: Sequence[float]) -> dict[str, float]:
    """Inclusive quantiles, a two-sided 10% trim and untrimmed sample CV in percent."""
    n = len(samples)
    if n < 32 or any(
        type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in samples
    ):
        raise ValueError("need at least 32 positive finite observations")
    values = sorted(samples)
    cuts = quantiles(values, n=100, method="inclusive")
    return {
        "n_samples": n,
        **{f"p{i:02d}": round(cuts[i - 1], 2) for i in (5, 50, 95, 99)},
        "trimmed_mean": round(fmean(values[n // 10 : -(n // 10)]), 2),
        "cv_pct": round(100 * stdev(values) / fmean(values), 3),
    }


Row = dict[str, object]
P21 = "P21_strided_sparse_gather_hbm"
P22 = "P22_multistream_pipe_contention"
P23 = "P23_hccl_message_size_regime"
P24 = "P24_grouped_matmul_ragged_dispatch"
OVERLAYS = Path(__file__).parent / "_data/calibration_overlays"


def _check(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"invalid calibration evidence: {field}")


def _obj(v: object) -> Row:
    if not isinstance(v, dict):
        raise ValueError("expected object")
    return cast(Row, v)


def _one(data: Row, key: str, **match: object) -> Row:
    rows = data[key]
    if not isinstance(rows, list):
        raise ValueError(key)
    (cell,) = (r for r in map(_obj, rows) if match.items() <= r.items())
    return cell


def _ns(cell: Row, key: str = "ns") -> list[float]:
    raw = cell[key]
    repeat = cell["repeat"] if "mnk" in cell else 1
    if (
        not isinstance(raw, list)
        or len(raw) != 64
        or type(repeat) is not int
        or repeat < 1
        or any(type(x) is not int or x <= 0 for x in raw)
    ):
        raise ValueError(f"invalid event samples: {key}")
    return [x / repeat for x in raw]


def _band(samples: list[float]) -> dict[str, float]:
    s = summarize(samples)
    del s["trimmed_mean"]
    return s


def _gather(data: Row, base: float) -> list[Row]:
    out: list[Row] = []
    for pool, rows, access in ((131072, 2048, "random"), (32768, 512, "strided")):
        for width in (128, 256, 512, 2048):
            shape = dict(row_bytes=width, selected_rows=rows, pool_rows=pool)
            cell = _one(data, "gather", access=access, **shape)
            rate = _band([width * rows * 1e9 / t for t in _ns(cell, "cold_ns")])
            for p in ("p05", "p50"):
                rate[f"retention_per_mille_{p}"] = round(1000 * rate[p] / base)
            out.append({**shape, **rate})
    return out


def _pipes(data: Row) -> list[Row]:
    out: list[Row] = []
    for mnk, side in (
        ([48, 2560, 6144], "cast"),
        ([24, 96, 5120], "norm"),
        ([48, 8192, 5120], "copy"),
        ([4096] * 3, "cast"),
    ):
        cell = _one(data, "pipes", mnk=mnk, side=side)
        cube, aux, wall = (_ns(cell, key) for key in ("cube_ns", "aux_ns", "wall_ns"))
        slow = summarize([1000 * w / max(c, a) for w, c, a in zip(wall, cube, aux, strict=True)])
        s = summarize(wall)
        out.append(
            {
                "concurrent_pipes": ["cube", "copy" if side == "copy" else "vector"],
                "shape_tag": "x".join(map(str, mnk))
                + "_bf16_plus_"
                + {"cast": "vec_cast", "copy": "async_d2d_copy", "norm": "rmsnorm"}[side],
                "n_samples": len(wall),
                "solo_max_ns_p50": median(map(max, cube, aux)),
                "solo_sum_ns_p50": median(c + a for c, a in zip(cube, aux, strict=True)),
                **{f"concurrent_wall_ns_{p}": s[p] for p in ("p05", "p50", "p95")},
                **{f"slowdown_vs_max_per_mille_{p}": round(slow[p]) for p in ("p50", "p95")},
                "cv_pct": s["cv_pct"],
            }
        )
    return out


def _matrix(data: Row) -> Row:
    props = re.search(r"cube_core_num=(\d+)", str(data["properties"]))
    if not props or not (cores := int(props[1])):
        raise ValueError("missing Cube count")
    modes = ["bf16", "int8"]
    if data["sku"] == "Ascend950DT_9582":
        modes += ["fp8_e4m3", "mxfp8", "mxfp4"]
    return {
        d: dict(
            bound_kind="rate_upper",
            unit="ops_per_s",
            notes=f"4096^3 graph replay, inputs ready, effective 2MNK/{cores} AIC",
            **summarize(
                [
                    2 * 4096**3 * 1e9 / cores / t
                    for t in _ns(_one(data, "matmul", dtype=d, mnk=[4096] * 3))
                ]
            ),
        )
        for d in modes
    }


def _grouped(data: Row, modes: Row) -> list[Row]:
    out: list[Row] = []
    for dtype in modes:
        mnk = [1024, 1536, 5120]
        cell = _one(data, "grouped", dtype=dtype, mnk=mnk)
        counts = _obj(cell["counts"])
        groups = [1, 3, 8, 15, 16, 17, 32, 932]
        _check(counts["uniform_ns"] == [128] * 8 and counts["ragged_ns"] == groups, "groups")
        u, r = _ns(cell, "uniform_ns"), _ns(cell, "ragged_ns")
        overhead = summarize([1000 * y / x for x, y in zip(u, r, strict=True)])
        out.append(
            dict(
                dtype=dtype,
                mnk=mnk,
                group_rows=groups,
                uniform_ns_p50=median(u),
                slowdown_per_mille_p50=round(overhead["p50"]),
                slowdown_per_mille_p95=round(overhead["p95"]),
                **_band(r),
            )
        )
    return out


def _collective(data: Row, peer: Row) -> tuple[Row, list[Row]]:
    out: list[Row] = []
    startup: Row = {}
    sizes = {1 << i for i in (*range(6, 17, 2), 17, *range(20, 27))}
    for size in sorted(sizes | {245760, 491520, 983040}):
        a, b = (_ns(_one(rank, "hccl", message_bytes=size)) for rank in (data, peer))
        times = list(map(max, a, b))
        if size == 64:
            startup = dict(
                bound_kind="latency_lower",
                unit="ns",
                **summarize(times),
                notes="2 ranks, 64 B FP32 HCCL AllReduce SUM, max rank time per single graph replay incl. dispatch",
            )
        out.append(
            dict(
                message_bytes=size,
                **_band(times),
                bytes_per_s_p50=round(median(size * 1e9 / t for t in times)),
            )
        )
    return startup, out


def _timestamp(v: object) -> float:
    if not isinstance(v, str) or not v.endswith("Z"):
        raise ValueError("UTC required")
    return datetime.fromisoformat(v).timestamp()


def replay(folder: Path) -> bytes:
    """Rebuild the compact overlay from both ranks and the coordinator's terminal state."""
    raw = (folder / "samples.json").read_bytes()
    receipt = (folder / "receipt.json").read_bytes()
    data = _obj(json.loads(raw))
    peer = _obj(data["peer"])
    status = _obj(json.loads(receipt))
    lease = _one(status, "leases")
    release = _obj(json.loads((folder / "release.json").read_bytes()))
    devices = data["devices"]
    _check(
        isinstance(devices, list)
        and len(devices) == 2
        and all(type(i) is int and i >= 0 for i in devices)
        and devices[0] != devices[1],
        "device pair",
    )
    _check(
        status["ok"] is True
        and lease["state"] == release["state"] == "released"
        and lease["reason"] == "released_clean"
        and lease["mode"] == release["mode"] == "exclusive"
        and lease["allowed_phy_ids"] == release["allowed_phy_ids"] == devices
        and lease["container_name"] == release["container"] == data["container"]
        and status["coordination_epoch"] == release["coordination_epoch"]
        and release["submission_state"] == "confirmed"
        and release["resources_released"] is True
        and release["receipt_unconfirmed"] is False
        and release["host_alias"] == data["host_alias"]
        and all(lease[k] == data[k] == release[k] for k in ("lease_id", "fence_token")),
        "lease",
    )
    start, end = lease["activated_at"], lease["released_at"]
    identity = ("sku", "devices", "lease_id", "fence_token", "container", "host_alias")
    stack = ("torch_npu_version", "cann_version", "worker_sha256", "n_samples", "event_unit")
    _check(
        data["sku"] in ("Ascend910B4", "Ascend950DT_9582")
        and data["mode"] == "all"
        and data["n_samples"] == 64
        and data["event_unit"] == "ns"
        and all(peer[k] == data[k] for k in identity + stack),
        "rank identity",
    )
    for i, r in enumerate((data, peer)):
        _check(
            isinstance(start, float)
            and isinstance(end, float)
            and 0 < end - start < 60
            and start <= _timestamp(r["sample_start"]) <= _timestamp(r["sample_end"]) <= end
            and r["rank"] == i,
            "sample interval",
        )
    logged = [
        r[8:]
        for r in (folder / "worker.out").read_bytes().splitlines()
        if r.startswith(b"SAMPLES ")
    ]
    _check(
        data["worker_sha256"] == sha256((folder / "measure.py").read_bytes()).hexdigest()
        and logged == [raw.rstrip()],
        "worker",
    )
    provenance = {
        k: data[k] for k in ("host_alias", "container", "cann_version", "torch_npu_version")
    }
    baseline = _obj(data["baseline"])
    _check(baseline["payload_bytes"] == 384 * 2**20, "baseline")
    bw = summarize([384 * 2**20 * 1e9 / t for t in _ns(baseline)])
    startup, curve = _collective(data, peer)
    modes = _matrix(data)
    overlay = dict(
        schema="mindie-calibration-overlay/1",
        sku=data["sku"],
        captured_utc=data["sample_end"],
        provenance=dict(
            **provenance,
            device_count_leased=2,
            lease_receipt_sha256=sha256(receipt).hexdigest(),
            raw_samples_sha256=sha256(raw).hexdigest(),
        ),
        supplemental_metrics={
            "P06_mmad": modes,
            "P01_datacopy": {
                "hbm_read_bytes_per_s": dict(
                    bound_kind="rate_upper",
                    unit="bytes_per_s",
                    **bw,
                    notes="384 MiB BF16 D2D payload counted once. P21 after same-size pressure, random in 128K pools, strided in 32K.",
                )
            },
            "P18_hccl_collective_band": {"startup_ns": startup},
        },
        coupled_primitives={
            P21: dict(
                unit="bytes_per_s",
                baseline_contiguous_p50=bw["p50"],
                regimes=_gather(data, bw["p50"]),
            ),
            P22: dict(unit="slowdown_per_mille", regimes=_pipes(data)),
            P23: dict(unit="ns_and_bytes_per_s", regimes=curve),
            P24: dict(unit="ns", regimes=_grouped(data, modes)),
        },
    )
    return (json.dumps(overlay, allow_nan=False, separators=(",", ":")) + "\n").encode()


def verify_cross_gen_calibration(folder: Path) -> str:
    """Check packaged distribution bytes against their original evidence. Return the SKU."""
    expected = replay(folder)
    sku = str(_obj(json.loads(expected))["sku"])
    _check((OVERLAYS / f"{sku}.json").read_bytes() == expected, "overlay mismatch")
    return sku


if __name__ == "__main__":
    sys.stdout.buffer.write(replay(Path(sys.argv[1])))
