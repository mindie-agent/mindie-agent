# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live-NPU verification that vocab-parallel embedding masks strictly [M, H] output."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_SHARD_START = 4096
_SHARD_ROWS = 4096
_HIDDEN = 128
_BATCH_M = 6


@pytest.mark.live_npu
@pytest.mark.case_timeout(25)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_vocab_embedding_masked_output_bounded_to_mh(tmp_path: Path) -> None:
    """Verify vocab-parallel embedding range mask executes MaskedFill on [M, H], not [V_shard, H]."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    arch = resolve_hardware_env(torch.npu.get_device_name(ordinal)).soc_arch

    shard_end = _SHARD_START + _SHARD_ROWS
    token_ids = torch.tensor([12, _SHARD_START, _SHARD_START + 7, shard_end - 1, shard_end, _SHARD_START + 3], dtype=torch.int64)
    in_shard = (token_ids >= _SHARD_START) & (token_ids < shard_end)
    local_ids = torch.where(in_shard, token_ids - _SHARD_START, 0).to(device)
    out_of_shard_mask = (~in_shard).unsqueeze(-1).to(device)

    row_values = torch.arange(1, _SHARD_ROWS + 1, dtype=torch.float32).unsqueeze(1).expand(_SHARD_ROWS, _HIDDEN).contiguous()
    weight_shard = row_values.to(device=device, dtype=torch.bfloat16)

    # Warmup outside capture.
    warm = torch.nn.functional.embedding(local_ids, weight_shard)
    warm.masked_fill_(out_of_shard_mask, 0)
    torch.npu.synchronize()

    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        looked_up = torch.nn.functional.embedding(local_ids, weight_shard)
        looked_up.masked_fill_(out_of_shard_mask, 0)
        torch.npu.synchronize()
        capture.step()

    assert tuple(looked_up.shape) == (_BATCH_M, _HIDDEN)
    assert looked_up.numel() == _BATCH_M * _HIDDEN
    assert looked_up.numel() < weight_shard.numel()

    expected_rows = torch.tensor([0.0, 1.0, 8.0, float(_SHARD_ROWS), 0.0, 4.0], dtype=torch.float32)
    expected = expected_rows.unsqueeze(1).expand(_BATCH_M, _HIDDEN)
    torch.testing.assert_close(looked_up.cpu().float(), expected, atol=0.0, rtol=0.0)

    (details,) = tmp_path.rglob("kernel_details.csv")
    rows = read_kernel_details(details)
    expected_lookup = "Embedding" if arch == "A5" else "GatherV2"
    assert tuple(row.kernel_type for row in rows) == (expected_lookup, "MaskedFill")
    masked_row = rows[1]
    assert masked_row.input_shapes is not None
    assert (_BATCH_M, _HIDDEN) in masked_row.input_shapes
    assert (_SHARD_ROWS, _HIDDEN) not in masked_row.input_shapes
