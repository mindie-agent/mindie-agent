# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent FIA tile, compulsory traffic and domain checks."""

import os
from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, PagedAttentionParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import ATTENTION_LEAF_DESCRIPTOR, FIA_ABI
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9382"


def _op(
    kv,
    *,
    q=1,
    b=1,
    g=8,
    h=4,
    d=128,
    v=0,
    window=0,
    sinks=False,
    layout="PA_BSND",
    phase="decode",
    lse=False,
):
    abi = ResolvedAbiCapability(
        "fused_infer_attention_score", FIA_ABI, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT
    )
    spec = AttentionKernelSpec(
        phase=phase,
        batch_size=b,
        query_tokens=q * b,
        num_q_heads=g * h,
        num_kv_heads=h,
        head_dim=d,
        v_head_dim=v or d,
        sequences=((q, kv),) * b,
        kv_layout=layout,
        window_size=window,
        return_lse=lse,
        paged=Slot.of(PagedAttentionParams(page_size=128, has_sinks=sinks)),
    )
    return PhysicalKernelOp(
        (0, 0, 0, "fia"),
        ("fia",),
        "attention",
        abi,
        (),
        (),
        spec,
        0,
        EMPTY_SLOT,
        0,
        "eager",
        (),
        (),
    )


def _eval(sku, op):
    hw = resolve_hardware_env(sku)
    p = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    lower_leaf_program(p, hw)
    return p


def _owners(p):
    return max(len(pl.units) for s, _ in p.stage_runs() for pl in s.placement if pl.pipe == "aic")


def _split(p):
    return any(stage.stage_id == "flashdecode_partials_write" for stage, _ in p.stage_runs())


@pytest.mark.parametrize(
    "kv,owners,split", [(32640, 32, True), (32641, 4, False), (32768, 4, False), (65536, 4, False)]
)
def test_arch35_gqa_template_uses_paged_s2_but_reads_only_live_tokens(kv, owners, split):
    # Paged S2 in the host template is ceil(kv/128)*128. A one-token
    # tail changes the branch, not the number of valid KV positions.
    p = _eval(_A5, _op(kv))
    assert (_owners(p), _split(p)) == (owners, split)
    assert p.useful_flops.value == (("bf16", 2 * kv * 32 * (128 + 128)),)
    assert p.total_work.total_aic_flops == 2 * 4 * 16 * (ceil(kv / 16) * 16) * (128 + 128)
    table = ceil(kv / 128) * 4
    assert (
        p.total_work.hbm_read_bytes == 2 * kv * 4 * 128 * 2 + 32 * 128 * 2 + ceil(table / 128) * 128
    )
    assert p.total_work.hbm_write_bytes == 32 * 128 * 2


@pytest.mark.parametrize(
    "kv,opts,owners,split",
    [
        (32768, {"g": 1}, 32, True),
        (32768, {"q": 4}, 4, False),
        (4096, {"d": 256}, 4, False),
        (4096, {"sinks": True}, 4, False),
        (4096, {"b": 16}, 32, False),
    ],
)
def test_arch35_flashdecode_requires_eligible_rows_and_cores(kv, opts, owners, split):
    p = _eval(_A5, _op(kv, **opts))
    assert (_owners(p), _split(p)) == (owners, split)


def test_arch35_swa_keeps_table_and_bounds_kv_rows():
    p = _eval(_A5, _op(4096, window=512))
    assert (_owners(p), _split(p)) == (4, False)
    assert p.useful_flops.value == (("bf16", 2 * 512 * 32 * (128 + 128)),)
    assert p.total_work.hbm_read_bytes == 2 * 512 * 4 * 128 * 2 + 32 * 128 * 2 + 128


@pytest.mark.parametrize("q,kv,group,heads", [(256, 8193, 2, 1), (128, 32769, 1, 1), (512, 2049, 4, 4)])
def test_flashdecode_split_prefill_uses_live_cells_and_conserves_tail(q, kv, group, heads):
    # A single row can span many S2 owners, and its last tile has one live key.
    # Split bands retain both the causal useful work and the padded issue count.
    op = _op(kv, q=q, g=group, h=heads, layout="TND", phase="prefill")
    op = replace(op, spec=replace(op.spec, paged=EMPTY_SLOT, variant="gqa_prefill"))
    p = _eval(_A5, op)
    assert _split(p)
    stages = {stage.stage_id: stage for stage in p.stages}
    body = ("qk", "pv", "s2_pipeline", "qk_next", "pv_next")
    assert all(stages[name].work.total_aic_flops > 0 for name in body)
    assert sum(stages[name].work.total_aic_flops for name in body) == p.total_work.total_aic_flops
    useful = sum(range(kv - q + 1, kv + 1)) * heads * group * 2 * (128 + 128)
    assert p.useful_flops.value == (("bf16", useful),)
    assert useful <= p.total_work.total_aic_flops
    for direction, expected in (("read", p.total_work.hbm_read_bytes), ("write", p.total_work.hbm_write_bytes)):
        assert sum(a.dram_service_bytes for s in p.stages for a in s.hbm_accesses if a.direction == direction) == expected


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die"
)
def test_live_fia_gqa_single_tail_token():
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    q = torch.zeros((1, 1, 4, 128), dtype=torch.float16, device="npu")
    k = torch.zeros((1, 513, 1, 128), dtype=torch.float16, device="npu")
    v = torch.zeros_like(k)
    v[:, 512] = 513
    out, _ = npu.npu_fused_infer_attention_score(
        q,
        k,
        v,
        num_heads=4,
        num_key_value_heads=1,
        input_layout="BSND",
        scale=128**-0.5,
        actual_seq_lengths=[1],
        actual_seq_lengths_kv=[513],
    )
    torch.testing.assert_close(
        out.cpu(), torch.ones(q.shape, dtype=torch.float16), atol=0.002, rtol=0
    )


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die"
)
def test_live_paged_fia_decode_gqa_owner_and_tail_sweep():
    """Check a synthetic TND/PA_BSND sweep against exact attention and the device clock.

    Pinned attention_v1.py::_get_kv_cache_view flattens the per-page
    (N,D) axes. A reversed page table and one nonzero V per request
    make a dropped final page, wrong head grouping or aliasing observable.
    """
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    hw = resolve_hardware_env(torch.npu.get_device_name(ordinal))
    batch, dim, page, repeats = 4, 128, 128, 4

    def check(tp: int, context: int) -> None:
        kv, heads, groups = context + 1, 64 // tp, 8 // tp
        pages = ceil(kv / page)
        q = torch.zeros((batch, heads, dim), dtype=torch.bfloat16, device=device)
        k = torch.zeros((batch * pages, page, groups * dim), dtype=q.dtype, device=device)
        v = torch.zeros_like(k)
        # Reverse physical pages and tag each request/head's last valid value.
        mapping = torch.arange(batch * pages - 1, -1, -1, dtype=torch.int32).view(batch, pages)
        table = mapping.to(device)
        expected = torch.arange(1, batch * groups + 1, dtype=torch.float32).view(batch, groups, 1)
        expected = expected.expand(batch, groups, dim)
        for i in range(batch):
            tail = (expected[i] * kv).reshape(-1).to(device=device, dtype=q.dtype)
            v[int(mapping[i, -1]), context % page] = tail

        def run():
            result, _ = npu.npu_fused_infer_attention_score(
                q, k, v, input_layout="TND", block_table=table, block_size=page,
                actual_seq_lengths=list(range(1, batch + 1)), actual_seq_lengths_kv=[kv] * batch,
                num_heads=heads, num_key_value_heads=groups, scale=dim**-0.5,
            )
            return result

        result = run()
        torch.testing.assert_close(
            result.cpu().float(), expected.repeat_interleave(heads // groups, dim=1),
            atol=0, rtol=2 * torch.finfo(q.dtype).eps,
        )
        first = torch.npu.Event(enable_timing=True)
        last = torch.npu.Event(enable_timing=True)
        first.record()
        for _ in range(repeats):
            run()
        last.record()
        torch.npu.synchronize()
        useful = 2 * batch * kv * heads * (dim + dim)
        # Every output consumes QK and PV. At most L2 capacity can be
        # resident before replay, independently of the page visitation order.
        compulsory_bytes = max(0, 2 * batch * kv * groups * dim * q.element_size() - hw.microarch.value.l2_bytes)
        bound_ms = max(
            useful / (hw.native_cube_peak_tflops("bf16") * 1e9),
            compulsory_bytes / (hw.microarch.value.hbm_read_gbps * 1e6),
        )
        assert first.elapsed_time(last) >= repeats * bound_ms > 0

    for tp, contexts in (
        (1, (256, 512, 1024, 4096, 8192, 32768)),
        (2, (256,)),
        (4, (8192, 16255, 16256, 16384, 32768)),
    ):
        for context in contexts:
            check(tp, context)
