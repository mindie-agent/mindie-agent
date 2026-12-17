# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run with torchrun inside a lease. Times are ns, rates count useful payload."""

import json
import math
import os
import sys
from collections.abc import Callable
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import fmean, median, pstdev, quantiles
from time import perf_counter_ns

N = 32
SIZE = 256 << 20
ROWS = (64, 128, 256, 512, 2048)
GROUPS = (16, 32, 64)
MESSAGES = (64, 128, 256, 512, 1024, *(1 << i for i in range(12, 27)))
Series = list[float]


def _worker(root: Path) -> None:
    ids = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    rank, count = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if count != len(ids) or count not in (1, 2, 4) or len(set(ids)) != count:
        raise ValueError("one local rank per leased die required")
    t, ext = import_module("torch"), import_module("torch_npu")
    npu, dist = ext.npu, t.distributed
    npu.set_device(rank)
    result: dict[str, Series] = {}

    def ones(*shape: int) -> object:
        return t.ones(shape, device="npu", dtype=t.bfloat16)

    # Keep the host ahead of short kernels. Prefix is outside both timing events.
    gate = ones(4096, 4096)

    def measure(key: str, op: Callable[..., object], *args: object, **kw: object) -> None:
        for _ in range(4):
            op(*args, **kw)
        for _ in range(32):
            t.mm(gate, gate)
        for _ in range(4):
            op(*args, **kw)
        events = [(npu.Event(enable_timing=True), npu.Event(enable_timing=True)) for _ in range(N)]
        for start, end in events:
            start.record()
            op(*args, **kw)
            end.record()
        npu.synchronize()
        result[key] = [a.elapsed_time(b) * 1e6 for a, b in events]

    if count > 1:
        dist.init_process_group("hccl")
        for peers in ["01", "02", "0123"] if count == 4 else ["01"]:
            group = (
                dist.new_group(list(map(int, peers))) if len(peers) < count else dist.group.WORLD
            )
            if str(rank) in peers:
                for length in MESSAGES:
                    buf = t.zeros(length // 2, device="npu", dtype=t.bfloat16)
                    out = t.empty_like(buf)
                    measure(f"{peers}/ar/{length}", dist.all_reduce, buf, group=group)
                    if length >= 4096:
                        measure(
                            f"{peers}/aa/{length}", dist.all_to_all_single, out, buf, group=group
                        )
            dist.barrier()
        dist.destroy_process_group()
    if not rank:
        pool = t.ones(SIZE * 8, dtype=t.bfloat16, device="npu")
        dst = t.empty_like(pool[: SIZE // 2])
        measure("copy", lambda: dst.copy_(pool[: SIZE // 2]))
        for row in ROWS:
            src = pool.view(-1, row // 2)
            for step in (1, 2, 8, 16):
                idx = t.arange(SIZE // row, device="npu") * step
                measure(f"g/{row}/{step}", t.index_select, src, 0, idx, out=dst.view(-1, row // 2))

        x, w = ones(4096, 2048), ones(2048, 2048)
        main, side = npu.current_stream(), npu.Stream()

        def cube() -> object:
            return t.mm(x, w)

        def concurrent() -> None:
            side.wait_stream(main)
            cube()
            with npu.stream(side):
                other()
            main.wait_stream(side)

        measure("cube", cube)
        for name, other in (("vector", t.ones_like(gate).float), ("cube", cube)):
            measure(name + "_solo", other)
            measure(name + "_both", concurrent)

        for m in (128, 4096):
            u = t.ones((m, 4096), dtype=t.bfloat16, device="npu")
            measure(f"cast/{m}", u.float)
            measure(f"sum/{m}", u.sum, -1, dtype=t.float32)

        tiny = t.zeros(32, device="npu")
        host: Series = []

        def burst() -> None:
            begin = perf_counter_ns()
            for _ in range(32):
                tiny.add_(1)
            host.append((perf_counter_ns() - begin) / 32)

        measure("burst", burst)
        result["host"] = host[-N:]

        x = ones(4096, 1024)
        for g in GROUPS:
            w = ones(g, 1024, 1024)
            base = 4096 // g
            for delta in (0, base // 2 + 1, base - 1):
                sizes = t.tensor(
                    [base + delta, base - delta] * (g // 2), device="npu", dtype=t.int64
                )
                measure(
                    f"mm/{g}/{delta}",
                    ext.npu_grouped_matmul,
                    [x],
                    [w],
                    group_list=sizes,
                    split_item=3,
                    group_type=0,
                    group_list_type=1,
                )
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve().name.removeprefix("cann-")
    record = dict(
        sku=npu.get_device_name(rank),
        cann_version=cann,
        torch_npu_version=ext.__version__,
        devices=list(map(int, ids)),
        samples_ns=result,
    )
    (root / f"{rank}.json").write_text(json.dumps(record))


def distribution(values: Series) -> dict[str, float]:
    if len(values) != N or not all(0 < v < math.inf for v in values):
        raise ValueError("invalid sample series")
    q = quantiles(values, n=100, method="inclusive")
    return {f"p{p:02}": round(q[p - 1]) for p in (5, 50, 95, 99)} | dict(
        cv_pct=round(100 * pstdev(values) / fmean(values), 3), n_samples=N
    )


def _ratio(a: Series, b: Series) -> Series:
    return [1000 * x / y for x, y in zip(a, b, strict=True)]


def summarize_calibration(raw: bytes, receipt: bytes, *, full: bool = False) -> dict[str, object]:
    doc, status = json.loads(raw), json.loads(receipt)
    (lease,) = status["leases"]
    ranks: list[dict[str, Series]] = doc["samples_ns"]
    if (
        lease["state"] != "released"
        or lease["reason"] != "released_clean"
        or lease["mode"] != "exclusive"
        or lease["fence_token"] != doc["fence"]
        or status["coordination_epoch"] != doc["epoch"]
        or lease["lease_id"] != doc["lease_id"]
        or lease["allowed_phy_ids"] != doc["devices"]
        or len(set(doc["devices"])) != len(ranks)
    ):
        raise ValueError("invalid lease")
    s = ranks[0]
    for a in (v for r in ranks for v in r.values()):
        distribution(a)

    def metric(a: Series, unit: str, notes: str) -> dict[str, object]:
        trim = N // 10
        return dict(
            distribution(a),
            trimmed_mean=round(fmean(sorted(a)[trim:-trim]), 2),
            notes=notes,
            unit=unit,
            bound_kind="latency_lower" if unit == "ns" else "rate_upper",
        )

    def rate(key: str, work: float) -> Series:
        return [work * 1e9 / x for x in s[key]]

    aiv = doc["aiv"]
    metrics = {
        "P09_vec_reduce_cast": dict(
            cast_bytes_per_s_per_aiv=metric(
                rate("cast/4096", 4096**2 * 6 / aiv),
                "bytes_per_s",
                f"4096^2 BF16->FP32 R+W/{aiv} AIV",
            ),
            vec_reduce_ops_per_s_per_aiv=metric(
                rate("sum/4096", 4096 * 4095 / aiv),
                "ops_per_s",
                f"4096^2 BF16 row sum FP32/{aiv} AIV",
            ),
        ),
        "P15_rts_stars": dict(
            host_submit_burst_ns=metric(s["host"], "ns", "Host ns/add, 32 async FP32[32]"),
            issue_interval_ns=metric(
                [v / 32 for v in s["burst"]], "ns", "Event ns/add, 32 queued FP32[32]"
            ),
        ),
    }
    gather = []
    for row in ROWS:
        for step in (1, 2, 8, 16) if full else (2, 8):
            key = f"g/{row}/{step}"
            retention = distribution(_ratio(s["copy"], s[key]))
            read = dict(
                distribution(rate(key, SIZE)),
                row_bytes=row,
                selected_rows=SIZE // row,
                pool_rows=SIZE // row * 16,
                stride_bytes=row * step,
                retention_per_mille_p05=retention["p05"],
                retention_per_mille_p50=retention["p50"],
            )
            gather.append(read)
    pipes = []
    for name in ("vector", "cube"):
        pairs = list(zip(s["cube"], s[name + "_solo"], strict=True))
        slow = list(map(max, pairs))
        wall = s[name + "_both"]
        stats = distribution(wall)
        factor = distribution(_ratio(wall, slow))
        pipe = dict(
            concurrent_pipes=["cube", name],
            shape_tag=f"4096x2048x2048_bf16_plus_{name}",
            solo_max_ns_p50=round(median(slow)),
            solo_sum_ns_p50=round(median(map(sum, pairs))),
            **{"concurrent_wall_ns_" + p: stats[p] for p in ("p05", "p50", "p95")},
            slowdown_vs_max_per_mille_p50=factor["p50"],
            slowdown_vs_max_per_mille_p95=factor["p95"],
            n_samples=N,
            cv_pct=stats["cv_pct"],
        )
        pipes.append(pipe)
    comm = []
    for key in (k for k in s if k[0] == "0"):
        peers, op, size = key.split("/")
        times = [max(pair) for pair in zip(*(ranks[int(i)][key] for i in peers), strict=True)]
        link = "+".join(dict.fromkeys(doc["topology"][0][int(i)] for i in peers[1:]))
        if size == "64":
            fabric = {"SIO": "package", "HCCS_SW": "node", "SIO+HCCS_SW": "node.ranks4"}[link]
            note = f"{len(peers)} ranks {link} BF16 all_reduce 64B, max event, 8 warmups, prequeued"
            band = metric(times, "ns", note)
            startup = metrics.setdefault("P18_hccl_collective_band", {})
            if peers == "01":
                startup["startup_ns"] = band
            startup[f"d2d_intra_{fabric}.startup_ns"] = band
        if full or int(size) in (4096, 67108864) or (size == "1048576" and len(peers) == 2):
            msg = dict(
                distribution(times),
                peers=peers,
                link=link,
                op="all_reduce" if op == "ar" else "all_to_all",
                ranks=len(peers),
                message_bytes=int(size),
                bytes_per_s_p50=round(median(int(size) * 1e9 / v for v in times)),
            )
            comm.append(msg)
    ragged = []
    for g in GROUPS:
        ref = s[f"mm/{g}/0"]
        base = 4096 // g
        for delta in (base // 2 + 1, base - 1):
            times = s[f"mm/{g}/{delta}"]
            loss = distribution(_ratio(times, ref))
            mm = dict(
                distribution(times),
                groups=g,
                rows=[base + delta, base - delta],
                uniform_ns_p50=round(median(ref)),
                slowdown_per_mille_p50=loss["p50"],
                slowdown_per_mille_p95=loss["p95"],
            )
            ragged.append(mm)
    return dict(
        schema="mindie-calibration-overlay/1",
        sku=doc["sku"],
        captured_utc=doc["captured_utc"],
        provenance=dict(
            doc["provenance"],
            device_count_leased=len(ranks),
            lease_receipt_sha256=sha256(receipt).hexdigest(),
            raw_samples_sha256=sha256(raw).hexdigest(),
        ),
        supplemental_metrics=metrics,
        coupled_primitives=dict(
            P21_strided_sparse_gather_hbm=dict(
                unit="bytes_per_s",
                baseline_contiguous_p50=round(median(rate("copy", SIZE))),
                regimes=gather,
            ),
            P22_multistream_pipe_contention=dict(unit="slowdown_per_mille", regimes=pipes),
            P23_hccl_message_size_regime=dict(unit="ns_and_bytes_per_s", regimes=comm),
            P24_grouped_matmul_ragged_dispatch=dict(unit="ns", regimes=ragged),
        ),
    )


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
