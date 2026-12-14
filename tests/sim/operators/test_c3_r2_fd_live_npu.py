# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast live-NPU synthetic check for paged FIA TND D=256 long-KV FlashDecode."""

from __future__ import annotations

import os
from math import ceil

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_HEAD_DIM = 256
_PAGE_SIZE = 128
_TIMING_REPEATS = 4


@pytest.mark.live_npu
@pytest.mark.case_timeout(28)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1",
    reason="requires an assigned Ascend die",
)
def test_live_paged_fia_tnd_d256_long_kv_and_tail_page() -> None:
    """Verify TND D=256 paged FIA across FD threshold, multi-head GQA, Q=16, and tail pages.

    Uses reversed physical block tables and tags each request/head's final valid
    value so any dropped tail page, wrong S2 512-block merge, or head aliasing
    breaks exact numerical output. Also validates device time against the
    compulsory HBM/Cube lower bound.
    """
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    hw = resolve_hardware_env(torch.npu.get_device_name(ordinal))
    arch = hw.microarch.value

    def run_case(*, q_len: int, kv_len: int, num_heads: int, num_kv_heads: int) -> None:
        pages = ceil(kv_len / _PAGE_SIZE)
        group = num_heads // num_kv_heads
        q = torch.zeros((q_len, num_heads, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        k = torch.zeros((pages, _PAGE_SIZE, num_kv_heads * _HEAD_DIM), dtype=q.dtype, device=device)
        v = torch.zeros_like(k)

        # Reverse physical page order so tail-page addressing cannot rely on identity indexing.
        mapping = torch.arange(pages - 1, -1, -1, dtype=torch.int32).view(1, pages)
        table = mapping.to(device)
        expected_heads = torch.arange(1, num_kv_heads + 1, dtype=torch.float32).view(1, num_kv_heads, 1)
        expected_heads = expected_heads.expand(1, num_kv_heads, _HEAD_DIM)
        last_pos = kv_len - 1
        # Place the sole nonzero V entry on the final valid token (including tail-page tokens).
        v[int(mapping[0, -1]), last_pos % _PAGE_SIZE] = (
            (expected_heads[0] * kv_len).reshape(-1).to(device=device, dtype=q.dtype)
        )

        def invoke() -> object:
            out, _ = npu.npu_fused_infer_attention_score(
                q,
                k,
                v,
                input_layout="TND",
                block_table=table,
                block_size=_PAGE_SIZE,
                actual_seq_lengths=[q_len],
                actual_seq_lengths_kv=[kv_len],
                num_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                scale=_HEAD_DIM**-0.5,
                sparse_mode=0,
            )
            return out

        result = invoke()
        expected = expected_heads.repeat_interleave(group, dim=1).expand(q_len, num_heads, _HEAD_DIM)
        torch.testing.assert_close(
            result.cpu().float(),
            expected,
            atol=0.0,
            rtol=2.0 * torch.finfo(q.dtype).eps,
        )

        start = torch.npu.Event(enable_timing=True)
        stop = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(_TIMING_REPEATS):
            invoke()
        stop.record()
        torch.npu.synchronize()

        useful_flops = 2 * q_len * kv_len * num_heads * (2 * _HEAD_DIM)
        compulsory_bytes = max(
            0,
            2 * kv_len * num_kv_heads * _HEAD_DIM * q.element_size() - arch.l2_bytes,
        )
        bound_ms = max(
            useful_flops / (hw.native_cube_peak_tflops("bf16") * 1e9),
            compulsory_bytes / (arch.hbm_read_gbps * 1e6),
        )
        assert start.elapsed_time(stop) >= _TIMING_REPEATS * bound_ms > 0.0

    # Below FD threshold (L=1023), exact threshold (L=1024), long KV (L=4096),
    # MTP Q=16 (Q*G=128), single-head & multi-head tail-page long KV (L=16392 = 128*128 + 8).
    for q_len, kv_len, num_heads, num_kv_heads in (
        (1, 1023, 32, 4),
        (1, 1024, 8, 1),
        (1, 4096, 32, 4),
        (16, 4096, 32, 4),
        (1, 16392, 32, 4),
    ):
        run_case(q_len=q_len, kv_len=kv_len, num_heads=num_heads, num_kv_heads=num_kv_heads)
