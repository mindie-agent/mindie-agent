# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<30s) live-NPU 2-rank HCCL selector boundary & P19 sync sanity test."""

from __future__ import annotations

import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.profiler.live_npu_bench_support import visible_live_phy_ids

_MIB = 1024 * 1024
_BOUNDARY_2P_ONESHOT_BYTES = 1_095_652
_BOUNDARY_2P_TWOSHOT_BYTES = 1_095_654
_P19_SYNC_ITERS = 32


@pytest.mark.live_npu
@pytest.mark.case_timeout(30)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires assigned live NPU pair")
def test_live_npu_2rank_hccl_boundary_and_p19_sanity() -> None:
    """Verify 2-rank BF16 AR boundary pair, AG/RS conservation, and small-payload sync timing."""
    visible_live_phy_ids(min_count=2)
    with TemporaryDirectory() as directory:
        result = run_owned(
            ProcessSpec(
                (
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(Path(__file__).resolve()),
                ),
                Deadline.from_timeout(28, cleanup_grace_s=2),
                env_overrides=(("TMPDIR", directory),),
            ),
        )
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"r2_hccl_p19_live_verified") == 2


def _run_live_rank() -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    device = f"npu:{rank}"
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=15))
    try:
        # 1. Exact 2-rank BF16 AllReduce conservation at 4KiB and 2B selector boundary pair.
        for byte_len in (4096, _BOUNDARY_2P_ONESHOT_BYTES, _BOUNDARY_2P_TWOSHOT_BYTES):
            buf = torch.full((byte_len // 2,), float(rank + 1), device=device, dtype=torch.bfloat16)
            dist.all_reduce(buf)
            assert buf.numel() * buf.element_size() == byte_len
            assert bool((buf == 3.0).all().item())

        # 2. 2-rank AllGather (2MiB total = 1MiB shard) and ReduceScatter conservation.
        shard_elems = _MIB // 2
        src = torch.full((shard_elems,), float(rank + 1), device=device, dtype=torch.bfloat16)
        gathered = torch.empty((2 * shard_elems,), device=device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(gathered, src)
        assert bool((gathered[:shard_elems] == 1.0).all().item())
        assert bool((gathered[shard_elems:] == 2.0).all().item())

        rs_in = torch.full((2 * shard_elems,), float(rank + 1), device=device, dtype=torch.bfloat16)
        rs_out = torch.empty((shard_elems,), device=device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(rs_out, rs_in)
        assert bool((rs_out == 3.0).all().item())

        # 3. Small 64B peer sync latency sanity (finite, positive, bounded).
        ping = torch.ones((32,), device=device, dtype=torch.bfloat16)
        dist.all_reduce(ping)
        torch_npu.npu.synchronize()
        t0 = time.perf_counter_ns()
        for _ in range(_P19_SYNC_ITERS):
            dist.all_reduce(ping)
        torch_npu.npu.synchronize()
        per_iter_us = (time.perf_counter_ns() - t0) / (_P19_SYNC_ITERS * 1_000.0)
        assert 0.0 < per_iter_us < 10_000.0
        print(f"r2_hccl_p19_live_verified rank={rank} sync_us={per_iter_us:.2f}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_live_rank()
