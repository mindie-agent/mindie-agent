# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for S-M1d request-bound dense FIA prefill, tiling, and decode parity."""
from __future__ import annotations

from dataclasses import replace

import pytest

pytestmark = pytest.mark.tier0

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.prediction.body_defaults import attention_defaults
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operators.attention import FIA_RECIPE, RECIPE_BY_ABI, build as build_attention
from mindie_agent.sim.prediction.operators.attention.attention import AttentionPolicy, gqa
from mindie_agent.sim.prediction.operators.attention.common import (
    ARCH22,
    ARCH35,
    AttentionContract,
    FIA_ABI,
    FiaPanelPlan,
    fia_host_tiling_key,
    shipping_fia_panel_plan,
)
from mindie_agent.sim.prediction.operators.sharedkv.split_core import (
    resolve_arch22_fia_gqa_tiling,
    resolve_arch35_fia_gqa_tiling,
)
from mindie_agent.sim.prediction.values.rewrite import input_ports
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec, RequestSpec, WorkloadSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView


A3_SKU = "Ascend910_9362"
A5_SKU = "Ascend950DT_9582"


def _machine(sku: str):
    return parse_hardware({"backend": "ascend", "sku": sku, "num_devices": 1, "ranks_per_node": 1})


def _geometry(machine, requests: tuple[RequestView, ...] = (), layout: str = "TND") -> Geometry:
    return replace(
        Geometry.from_devices(machine.dies),
        requests=requests,
        layout=layout,
    )


def _dense_model(
    *,
    num_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    v_head_dim: int = 0,
    dtype: str = "bf16",
    kv_dtype: str | None = None,
    noncausal: bool = False,
    window: int = 0,
) -> tuple[ModelSpec, LayerPlan]:
    eff_kv = dtype if kv_dtype is None else kv_dtype
    plan = LayerPlan(
        index=0,
        attention="gqa",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim or head_dim,
        noncausal_attention=noncausal,
        window=window,
    )
    model = ModelSpec(
        name="synthetic_dense_gqa",
        layers=1,
        hidden_size=num_heads * head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=num_heads * head_dim,
        vocab_size=32000,
        activation_dtype=dtype,
        compute_dtype=dtype,
        kv_dtype=eff_kv,
        quant=replace(quant_preset(dtype), kv_dtype=eff_kv),
        layer_plans=(plan,),
    )
    return model, plan


def test_shipping_panel_plan_and_split_core_across_d64_to_d512_arch22_arch35():
    """Arch22 & Arch35 shipping plans cover D=64..512 without 4x128 or wide-D crash."""
    for dim in (64, 128, 192, 256, 512):
        for dtype in ("bf16", "fp16"):
            contract = AttentionContract(
                512, 16, 2, dim, dim, sequences=((512, 4096),),
                phase="prefill", causal=True, kv_layout="TND", abi=FIA_ABI,
            )
            p22 = shipping_fia_panel_plan(contract, ARCH22, dtype=dtype)
            p35 = shipping_fia_panel_plan(contract, ARCH35, dtype=dtype)
            assert sum(p22.k_panels) == dim and sum(p22.v_panels) == dim
            assert sum(p35.k_panels) == dim and sum(p35.v_panels) == dim
            assert p22.c2_via_gm is True
            assert p22.tiling_key == fia_host_tiling_key(ARCH22, dim, dim, dtype, phase="prefill", causal=True)
            assert p35.tiling_key == fia_host_tiling_key(ARCH35, dim, dim, dtype, phase="prefill", causal=True)
            if dim == 512:
                # Fix: Arch35 D=512 uses 2x256 panels (NOT 4x128); Arch22 also uses 2x256 cleanly.
                assert p35.k_panels == (256, 256) and p35.v_panels == (256, 256)
                assert p22.k_panels == (256, 256) and p22.v_panels == (256, 256)

    # Arch22 PFA D>=200 starts 64/512/8 (not 512/512 or Souter=32).
    part22_256 = resolve_arch22_fia_gqa_tiling(
        sequences=((2048, 131072),), num_heads=3, num_kv_heads=1, block_size=128,
        paged=False, aic_count=20, layout="TND", causal=True, head_dim=256, v_head_dim=256, is_decode=False,
    )
    assert (part22_256.m_tile, part22_256.s2_tile, part22_256.ub_souter_rows) == (64, 512, 8)
    assert part22_256.c2_via_gm is True

    part35_512 = resolve_arch35_fia_gqa_tiling(
        sequences=((896, 8192), (896, 8192)), num_heads=16, num_kv_heads=2,
        head_dim=512, v_head_dim=512, block_size=128, paged=False,
        aic_count=32, l2_bytes=192 * 1024 * 1024, causal=True, is_decode=False, layout="TND",
    )
    assert (part35_512.m_tile, part35_512.s2_tile, part35_512.c2_via_gm) == (64, 128, True)
    assert part35_512.ub_footprint_bytes <= 256 * 1024

    # Host dispatch gate rejects D > 512 and non-BF16/FP16 dtypes.
    assert fia_host_tiling_key(ARCH35, 512, 512, "bf16") is not None
    assert fia_host_tiling_key(ARCH35, 512, 512, "fp16") is not None
    assert fia_host_tiling_key(ARCH35, 640, 640, "bf16") is None
    assert fia_host_tiling_key(ARCH35, 128, 128, "fp32") is None


SKU_BY_TAG = {"A3": A3_SKU, "A5": A5_SKU}


@pytest.mark.parametrize("arch_tag,arch_id", [("A3", ARCH22), ("A5", ARCH35)])
@pytest.mark.parametrize("dim", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype,causal", [("bf16", True), ("fp16", False)])
def test_ragged_chunked_dense_fia_prefill_builds_end_to_end(arch_tag, arch_id, dim, dtype, causal):
    """Ragged/chunked dense GQA prefill binds via make_attention_op & lowers via dense_fia."""
    mach = _machine(SKU_BY_TAG[arch_tag])
    model, plan = _dense_model(
        num_heads=8, num_kv_heads=2, head_dim=dim, v_head_dim=dim,
        dtype=dtype, noncausal=not causal,
    )
    views = (
        RequestView("r0", q_len=256, context=1024, samples=False, phase="prefill", padded_q_len=256),
        RequestView("r1", q_len=128, context=0, samples=False, phase="prefill", padded_q_len=128),
    )
    res = gqa(
        prefix="l0", plan=plan, views=views, stage=0, deps="in",
        model=model, parallel=ParallelSpec(), quant=model.quant,
        mode="prefill", padded_tokens=384, policy=AttentionPolicy(fused_batch=True, kv_storage="paged"),
        machine=mach, runtime=Software(),
    )
    attn_op = next(op for op in res.ops if op.family == "attention")
    meta = dict(attn_op.metadata)
    assert attn_op.recipe == RECIPE_BY_ABI[FIA_ABI] == FIA_RECIPE
    assert meta["native_kind"] == FIA_ABI
    assert meta["attention_contract"]["sequences"] == ((256, 1280), (128, 128))
    assert meta["attention_contract"]["causal"] is causal
    assert meta["fia_tiling_key"] == fia_host_tiling_key(arch_id, dim, dim, dtype, phase="prefill", causal=causal)
    ports = input_ports(attn_op)
    assert any(p.get("output") == "query" for p in ports)
    assert "gqa_prefill" in meta and "attention_tensor_view" in meta and "memory_accesses" in meta

    op_plan = build_attention(attn_op, _geometry(mach, views, layout="TND"))
    assert op_plan.work.matrix[dtype] > 0.0
    assert op_plan.work.resources["hbm"] >= attn_op.hbm_bytes
    if arch_id == ARCH22:
        # Arch22 prices L0C->GM->UB->GM->L1 scratch/workspace explicitly.
        assert op_plan.work.resources.get("fixpipe", 0.0) > 0.0
        assert op_plan.work.resources.get("mte2_aiv", 0.0) > 0.0
        assert op_plan.work.resources.get("mte3", 0.0) > 0.0
        assert op_plan.metadata["c2_via_gm"] is True


def test_per_request_preservation_fia_template_split_core_and_overrides():
    """Unbatched/batched views preserve Dqk!=Dv, spans, padding, overrides; fia_template runs SplitCore."""
    mach = _machine(A5_SKU)
    model, plan = _dense_model(num_heads=8, num_kv_heads=2, head_dim=192, v_head_dim=128, dtype="bf16")
    views = (
        RequestView("r0", q_len=128, context=512, samples=False, phase="prefill",
                    query_ranges=((0, 64), (64, 128)), padded_q_len=192),
        RequestView("pad", q_len=0, context=0, samples=False, phase="prefill", padding=True),
    )

    # Unbatched (fused_batch=False): non-padding request preserves spans, Dqk!=Dv, ports, padded_shape.
    res_unb = gqa(
        prefix="l0", plan=plan, views=views, stage=0, deps="in",
        model=model, parallel=ParallelSpec(), quant=model.quant,
        mode="prefill", padded_tokens=192, policy=AttentionPolicy(fused_batch=False),
        machine=mach, runtime=Software(),
    )
    attn_ops = [op for op in res_unb.ops if op.family == "attention"]
    r0_op = next(op for op in attn_ops if op.requests == ("r0",))
    r0_contract = dict(r0_op.metadata)["attention_contract"]
    assert r0_op.recipe == FIA_RECIPE
    assert (r0_contract["head_dim"], r0_contract["v_head_dim"]) == (192, 128)
    assert r0_contract["sequence_query_spans"] == (((512, 576), (576, 640)),)
    assert r0_op.padded_shape[0] == 192

    # Explicit recipe override wins over dense FIA default.
    pinned_rt = Software(kernels={"recipes": {"flash_attention": {"kind": "tiled_pointwise"}}})
    res_ovr = gqa(
        prefix="l0", plan=plan, views=views[:1], stage=0, deps="in",
        model=model, parallel=ParallelSpec(), quant=model.quant,
        mode="prefill", padded_tokens=192, policy=AttentionPolicy(fused_batch=True),
        machine=mach, runtime=pinned_rt,
    )
    ovr_op = next(op for op in res_ovr.ops if op.family == "attention")
    assert ovr_op.recipe == "flash_attention"

    # Supplying fia_template MUST NOT skip _resolve_native_tiling SplitCore.
    tmpl = FiaPanelPlan((128, 128), (128, 128), 1, 2, 2, 3, 2, 2, 2)
    contract_tmpl = AttentionContract(
        1024, 16, 2, 256, 256, sequences=((1024, 8192),),
        phase="prefill", causal=True, kv_layout="TND", abi=FIA_ABI, fia_template=tmpl,
    )
    from mindie_agent.sim.prediction.operators.attention import make_attention_op
    op_tmpl = make_attention_op(contract_tmpl, op_id="t0", requests=("r0",), dtype="bf16")
    plan_tmpl = build_attention(op_tmpl, _geometry(mach, (RequestView("r0", 1024, 7168, False, "prefill"),)))
    assert "host_m_tile" in plan_tmpl.metadata and plan_tmpl.metadata["host_used_cores"] > 1


def test_decode_fia_parity_and_body_defaults_gate():
    """Decode retains staged_gqa_decode & Arch35 decode tiling; prefill installs gqa_prefill."""
    workload = WorkloadSpec((RequestSpec("r0", arrival_ms=0.0, prompt_tokens=512, output_tokens=1),))
    for sku in (A3_SKU, A5_SKU):
        mach = _machine(sku)
        model, _ = _dense_model(num_heads=16, num_kv_heads=2, head_dim=128, dtype="bf16")
        case = Case(
            model=model,
            machine=mach,
            runtime=Software(),
            workload=workload,
        )
        _, sel_dec = attention_defaults(case, "decode", tokens=1)
        assert sel_dec["gqa_tiles"]["kind"] == "staged_gqa_decode"
        assert not any(r["family"] == "gqa_prefill" for r in sel_dec["selections"])

        _, sel_pref = attention_defaults(case, "prefill", tokens=512)
        pref_rec = next(r for r in sel_pref["selections"] if r["family"] == "gqa_prefill")
        assert pref_rec["selection"] == "default_installed"
        assert pref_rec["abi"] == FIA_ABI and pref_rec["recipe"] == FIA_RECIPE

        # Decode Arch35 tiling parity (Souter=32 -> M=64, Sinner=256, c2_via_gm=False).
        if sku == A5_SKU:
            dec_part = resolve_arch35_fia_gqa_tiling(
                sequences=((1, 4096),), num_heads=16, num_kv_heads=2,
                head_dim=128, v_head_dim=128, block_size=128, paged=True,
                aic_count=32, l2_bytes=192 * 1024 * 1024, causal=True, is_decode=True,
            )
            assert (dec_part.m_tile, dec_part.s2_tile, dec_part.c2_via_gm) == (64, 256, False)

    # Quantized KV (int8) does not install nonquant dense FIA prefill.
    mach5 = _machine(A5_SKU)
    q_model, _ = _dense_model(head_dim=128, dtype="bf16", kv_dtype="int8")
    q_case = Case(model=q_model, machine=mach5, runtime=Software(), workload=workload)
    _, sel_q = attention_defaults(q_case, "prefill", tokens=512)
    q_rec = next(r for r in sel_q["selections"] if r["family"] == "gqa_prefill")
    assert q_rec["selection"] == "preserved"
    assert q_rec["reason"] == "gqa_prefill_kv_dtype_outside_fia_domain"
