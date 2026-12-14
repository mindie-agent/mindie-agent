# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Two-die A5 MegaMoe numerical contract for an MXFP8 peer window."""

from __future__ import annotations

import importlib.util
import os
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.live_npu_arch import require_live_arch

_H, _I, _K, _LOCAL = 2048, 512, 8, 128
_OFFSET = 21


def _ids(rank: int, rows: int) -> list[list[int]]:
    # Both dies send four slots per row to each rank. For 16 input
    # rows this gives 85 active banks, with 43 touched by both ranks.
    return [[_OFFSET * rank + 4 * row + j + target * _LOCAL for target in range(2) for j in range(4)]
            for row in range(rows)]


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires two assigned Ascend 950 dies")
def test_live_a5_megamoe_paired_scale_wave_roundtrip():
    if importlib.util.find_spec("cann_ops_transformer") is None:
        pytest.skip("requires cann_ops_transformer provider")
    visible_live_phy_ids(min_count=2)
    torch, _ = require_live_npu()
    require_live_arch(torch.npu.get_device_name(torch.npu.current_device()), "A5")
    with TemporaryDirectory() as directory:
        result = run_owned(ProcessSpec(
            (sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
             str(Path(__file__).resolve())),
            Deadline.from_timeout(72, cleanup_grace_s=3), env_overrides=(("TMPDIR", directory),),
        ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"MegaMoe paired MX roundtrip verified") == 2


def _run_rank() -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    try:
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe
    except ImportError as exc:
        raise RuntimeError("live prerequisite cann_ops_transformer.ops.mega_moe unavailable") from exc
    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=32))
    try:
        device = torch.device("npu", rank)
        dist.all_reduce(torch.ones(1, device=device))
        # The caller passes per-expert ND matrices in (N,K) order.
        # One nonzero gate, one nonzero up projection, and a distinct
        # output channel per expert isolate every local and remote route.
        w1 = torch.zeros((_LOCAL, 2 * _I, _H), dtype=torch.uint8)
        w2 = torch.zeros((_LOCAL, _H, _I), dtype=torch.uint8)
        one, gate = torch.tensor((1, 16), dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8).tolist()
        w1[:, 0, 0], w1[:, _I, 32] = gate, one
        idx = torch.arange(_LOCAL)
        w2[idx, idx + rank * _LOCAL, 0] = one
        # E8M0 has exponent bias 127. The two neighboring scale bytes
        # multiply the gate by 1 and the up branch by 2 respectively.
        sf1 = torch.full((_LOCAL, 2 * _I, _H // 64, 2), 127, dtype=torch.uint8)
        sf1[:, _I, 0, 1] = 128
        sf2 = torch.full((_LOCAL, _H, _I // 64, 2), 127 + rank, dtype=torch.uint8)
        planes = [[t.clone() for t in data.view(dtype).to(device).unbind()] for data, dtype in (
            (w1, torch.float8_e4m3fn), (w2, torch.float8_e4m3fn),
            (sf1, torch.float8_e8m0fnu), (sf2, torch.float8_e8m0fnu),
        )]
        buffer = get_symm_buffer_for_mega_moe(
            dist.group.WORLD, num_experts=2 * _LOCAL, num_max_tokens_per_rank=16, num_topk=_K,
            hidden=_H, intermediate_hidden=_I, dispatch_quant_mode=4, dispatch_quant_out_dtype=torch.float8_e4m3fn,
            combine_quant_mode=0,
        )
        try:
            for rows in (1, 16, 1):
                ids = torch.tensor(_ids(rank, rows), dtype=torch.int32)
                x = torch.zeros((rows, _H), dtype=torch.bfloat16)
                x[:, 0] = 1
                x[:, 32] = 2 ** ((torch.arange(rows) + rank) % 4)
                scores = torch.full((rows, _K), 1 / _K, device=device, dtype=torch.float32)
                output, counts = mega_moe(
                    x.to(device), ids.to(device), scores, planes[0], planes[1], buffer,
                    l1_weights_sf=planes[2], l2_weights_sf=planes[3],
                )
                # SiLU(16) rounds to 16 in the output MX block. Every
                # remaining scalar is a power of two, exactly representable.
                expected = torch.zeros_like(x)
                for i, picks in enumerate(ids.tolist()):
                    for expert in picks:
                        expected[i, expert] = 16 * 2 * x[i, 32] * (1 + expert // _LOCAL) / _K
                histogram = [0] * _LOCAL
                for source in range(2):
                    for picks in _ids(source, rows):
                        for expert in picks:
                            if expert // _LOCAL == rank:
                                histogram[expert % _LOCAL] += 1
                assert counts.dtype == torch.int32
                assert counts.cpu().tolist() == histogram
                torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
            dist.barrier()
            print("MegaMoe paired MX roundtrip verified", flush=True)
        finally:
            buffer.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_rank()
