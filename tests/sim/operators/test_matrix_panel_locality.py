# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for CANN matrix host tiling, ND2NZ locality, and grouped sector unions."""
from __future__ import annotations

from dataclasses import replace
import pytest

from mindie_agent.sim import compose_case, parse_case
from mindie_agent.sim.prediction.call_builders import build_aclnn_call
from mindie_agent.sim.prediction.graph_analysis import graph_costs
from mindie_agent.sim.prediction.operators.matrix.matrix_mapping import (
    MappedMatmul,
    matrix_geometry,
)
from mindie_agent.sim.prediction.operators.matrix.matrix_mapping_owners import (
    DAV2201_ND2NZ_B_L0B_RATIO,
    _group_major_wave_tiles,
    grouped_wave_address_runs,
    is_dav2201_int8_quant_matmul,
    primitive_cold_hbm_bps,
    primitive_nd2nz_mte2_rate_bps_per_aic,
    primitive_p01_scaling_bps,
    primitive_p02_l0_bps_per_aic,
    primitive_wave_cold_hbm_per_owner_bps,
    weight_l2_cache_disabled,
)
from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun

pytestmark = pytest.mark.tier0

_CALIBRATED_SKUS = {
    "a3": "Ascend910_9362",
    "a5": "Ascend950DT_9582",
}
_CASE_CACHE: dict[str, object] = {}


def _single_die_case(arch_key: str):
    if arch_key not in _CASE_CACHE:
        sku = _CALIBRATED_SKUS[arch_key]
        _CASE_CACHE[arch_key] = parse_case(
            compose_case(
                "qwen3-32b", sku, layers=1, tp=1, dp=1,
                num_devices=1, prompt_tokens=1, output_tokens=1,
            )
        )
    return _CASE_CACHE[arch_key]


def _run_matrix_probe(arch_key: str, args: dict):
    case = _single_die_case(arch_key)
    call = build_aclnn_call(args)
    captured: dict[str, object] = {}
    orig_select = MappedMatmul.select

    def _spy(self, context, *p_args, **p_kwargs):
        recipe, record = orig_select(self, context, *p_args, **p_kwargs)
        captured["recipe"] = recipe
        captured["context"] = context
        captured["record"] = record
        return recipe, record

    MappedMatmul.select = _spy
    try:
        res = graph_costs(case, call.ops, recipes=call.recipes, isolated=False)
    finally:
        MappedMatmul.select = orig_select
    return res["duration_ms"] * 1000.0, captured["recipe"], captured["context"]


def test_arch35_skinny_bf16_host_tiling_base_m_and_overrides() -> None:
    """DAV_3510 skinny BF16 keeps CANN baseM across [128, 255] and M=2048 while honoring overrides."""
    # [128, 255] must not shrink to 16/32/64 subtiles or dispatch Stream-K.
    for m_rows in (128, 160, 232, 255):
        for n_cols in (1, 16, 32, 64):
            _dur, recipe, ctx = _run_matrix_probe(
                "a5", {"api": "aclnnMatmul", "m": m_rows, "n": n_cols, "k": 4096, "dtype": "bf16"},
            )
            assert recipe.tile_m == 128
            assert recipe.k_splits == 1
            assert matrix_geometry(ctx, recipe).nm == (1 if m_rows == 128 else 2)

    # M=2048, N=32, K=7168 retains CANN baseM=256 (8 AICs @ P01 ~25.7-26.6 us).
    dur_us, recipe_2048, ctx_2048 = _run_matrix_probe(
        "a5", {"api": "aclnnMatmul", "m": 2048, "n": 32, "k": 7168, "dtype": "bf16"},
    )
    geom_2048 = matrix_geometry(ctx_2048, recipe_2048)
    assert recipe_2048.tile_m == 256
    assert recipe_2048.k_splits == 1
    assert geom_2048.nm == 8 and geom_2048.tiles == 8
    assert 23.0 <= dur_us <= 29.0

    # Composed profile multi-tile catalog (including 64/32/16 subtiles) also keeps baseM=256.
    profile_catalog = (
        (256, 256, 64), (256, 128, 128), (128, 128, 128), (64, 128, 128), (32, 128, 128),
    )
    catalog_recipe, _ = MappedMatmul(candidates=profile_catalog).select(ctx_2048)
    assert catalog_recipe.tile_m == 256 and catalog_recipe.k_splits == 1

    # Explicit non-macro candidate override still wins over default CANN host tiling.
    override_recipe, _ = MappedMatmul(candidates=((64, 32, 64),)).select(ctx_2048)
    assert (override_recipe.tile_m, override_recipe.tile_n, override_recipe.tile_k) == (64, 32, 64)

    # Wide BF16 (N=256, 4096) and FP32 skinny controls remain unaffected.
    _wide_dur, wide_recipe, _ = _run_matrix_probe(
        "a5", {"api": "aclnnMatmul", "m": 2048, "n": 4096, "k": 7168, "dtype": "bf16"},
    )
    assert wide_recipe.tile_m == 256 and wide_recipe.tile_n == 256 and wide_recipe.k_splits == 1

    _fp32_dur, fp32_recipe, _ = _run_matrix_probe(
        "a5", {"api": "aclnnMatmul", "m": 2048, "n": 32, "k": 7168, "dtype": "fp32"},
    )
    assert fp32_recipe.tile_m == 64 and fp32_recipe.tile_n == 32


def test_dav2201_nd2nz_separates_cold_hbm_warm_l2_and_l1_l0_across_m_tiles() -> None:
    """DAV_2201 separates cold HBM (m_tiles=1), warm L2->L1 ND2NZ (m_tiles=2..4), and L1->L0."""
    dur_small, rec_small, ctx_small = _run_matrix_probe(
        "a3",
        {
            "api": "aclnnQuantBatchMatmulV3", "m": 1, "n": 6144, "k": 2048,
            "dtype": "int8", "output_dtype": "bf16",
        },
    )
    geom_small = matrix_geometry(ctx_small, rec_small)
    assert rec_small.tile_n == 128
    assert geom_small.nm == 1
    assert weight_l2_cache_disabled(
        ctx_small, m_tiles=1, row_bytes=128, stride_bytes=6144, is_grouped=False,
    ) is True
    assert weight_l2_cache_disabled(
        ctx_small, m_tiles=2, row_bytes=128, stride_bytes=6144, is_grouped=False,
    ) is False
    assert 50.0 <= dur_small <= 80.0

    # Metadata cache-mode override takes precedence over default rule.
    forced_on = replace(
        ctx_small,
        op=replace(ctx_small.op, metadata=ctx_small.op.metadata + (("l2_weight_cache_disable", False),)),
    )
    assert weight_l2_cache_disabled(
        forced_on, m_tiles=1, row_bytes=128, stride_bytes=6144, is_grouped=False,
    ) is False

    # Inspect m_tiles=1..4 on a medium/large A3 int8 matmul context.
    _dur_lg, _rec_lg, ctx_lg = _run_matrix_probe(
        "a3",
        {
            "api": "aclnnQuantBatchMatmulV3", "m": 3584, "n": 16384, "k": 5120,
            "dtype": "int8", "output_dtype": "bf16",
        },
    )
    a_tile = 128 * 5120
    b_tile = 256 * 5120
    rates = [
        primitive_nd2nz_mte2_rate_bps_per_aic(
            ctx_lg, 20, a_tile, b_tile,
            weight_layout="ND", row_bytes=256, stride_bytes=16384, m_tiles=mt,
        )
        for mt in (1, 2, 3, 4, 28)
    ]
    assert all(r is not None and r > 0.0 for r in rates)
    # Strictly monotonic cold->warm ramp across m_tiles=1..4 without dropping ND2NZ.
    assert rates[0] < rates[1] < rates[2] < rates[3] < rates[4]
    single_warm = primitive_p01_scaling_bps(ctx_lg, 1, warm=True)
    l0a, l0b = primitive_p02_l0_bps_per_aic(ctx_lg)
    b_warm_cap = min(single_warm, DAV2201_ND2NZ_B_L0B_RATIO * l0b)
    theoretical_warm_limit = (a_tile + b_tile) / (a_tile / single_warm + b_tile / b_warm_cap)
    assert rates[3] < theoretical_warm_limit
    assert rates[4] < theoretical_warm_limit
    # FRACTAL_NZ bypasses the asymmetric DAV_2201 ND2NZ B cap, and L1->L0 stays distinct.
    nz_rate = primitive_nd2nz_mte2_rate_bps_per_aic(
        ctx_lg, 20, a_tile, b_tile,
        weight_layout="FRACTAL_NZ", row_bytes=256, stride_bytes=16384, m_tiles=4,
    )
    assert nz_rate is not None and nz_rate > rates[4]
    assert l0a > l0b > b_warm_cap


def test_address_run_sector_union_distinguishes_contiguous_from_strided_and_experts() -> None:
    """AddressRun sector unions distinguish stride=256 (512B) from stride=6144 (1024B)."""
    assert AddressRun(0, 2, 256, 256).sector_union_bytes(512) == 512
    assert AddressRun(0, 2, 256, 6144).sector_union_bytes(512) == 1024

    # Same expert adjacent N-offsets coalesce into one 512B run (100% sector efficiency).
    _plan_adj, spans_adj, useful_adj, union_adj = grouped_wave_address_runs(
        wave_tiles=((0, 0, 256), (0, 256, 256)),
        stride_bytes=6144, panel_rows=4, sector_bytes=512,
    )
    assert spans_adj == ((512, 2048),)
    assert useful_adj == 2048 and union_adj == 2048

    # Distinct experts at the same N-offset stay disjoint (50% sector efficiency).
    _plan_exp, spans_exp, useful_exp, union_exp = grouped_wave_address_runs(
        wave_tiles=((0, 0, 256), (1, 0, 256)),
        stride_bytes=6144, panel_rows=4, sector_bytes=512,
    )
    assert spans_exp == ((256, 1024), (256, 1024))
    assert useful_exp == 2048 and union_exp == 4096

    # Non-adjacent N-offsets within one expert also stay disjoint (50% sector efficiency).
    _plan_gap, spans_gap, useful_gap, union_gap = grouped_wave_address_runs(
        wave_tiles=((0, 0, 256), (0, 512, 256)),
        stride_bytes=6144, panel_rows=4, sector_bytes=512,
    )
    assert spans_gap == ((256, 1024), (256, 1024))
    assert useful_gap == 2048 and union_gap == 4096


def test_grouped_wave_cold_hbm_unions_and_control_invariants() -> None:
    """Grouped wave unions coalesce multi-tile expert spans while locking dense/A5 controls."""
    dur_gmm, _rec_gmm, ctx_gmm = _run_matrix_probe(
        "a3",
        {
            "api": "aclnnGroupedMatmulV4", "m": 70, "n": 6144, "k": 2048,
            "groups": 16, "dtype": "int8", "output_dtype": "bf16",
        },
    )
    # 20 cores on nn=24 coalesce contiguous N-tiles per expert well above single-stripe 462 GB/s.
    wave0_bps = primitive_cold_hbm_bps(
        ctx_gmm, active_cores=20, row_bytes=256, stride_bytes=6144,
        total_tiles=384, is_grouped=True, is_full_row_coalesced=False,
        m_tiles=1, panel_rows=2048, nn_tiles=24, wave_start=0,
    )
    per_owner_bps = primitive_wave_cold_hbm_per_owner_bps(
        ctx_gmm, cold_tiles=384, row_bytes=256, stride_bytes=6144,
        is_grouped=True, is_full_row_coalesced=False, nn_tiles=24,
        m_tiles=1, panel_rows=2048,
    )
    assert wave0_bps is not None and wave0_bps > 900e9
    assert per_owner_bps is not None and (per_owner_bps * 20.0) > 850e9
    assert 190.0 <= dur_gmm <= 255.0

    # A3 dense BF16 control remains locked near 19.44 us (obs 19.64 us).
    dur_a3_ctrl, rec_a3_ctrl, _ = _run_matrix_probe(
        "a3", {"api": "aclnnMatmul", "m": 34, "n": 384, "k": 4096, "dtype": "bf16"},
    )
    assert rec_a3_ctrl.tile_m == 16 and rec_a3_ctrl.tile_n == 128
    assert 18.8 <= dur_a3_ctrl <= 20.2

    # A5 BF16 grouped single-active-expert full-row wave stays contiguous without strided throttling.
    _dur_a5_gmm, _rec_a5_gmm, ctx_a5_gmm = _run_matrix_probe(
        "a5",
        {
            "api": "aclnnGroupedMatmulV4", "m": 8, "n": 7168, "k": 2048,
            "groups": 8, "dtype": "bf16",
        },
    )
    a5_wave_bps = primitive_cold_hbm_bps(
        ctx_a5_gmm, active_cores=28, row_bytes=512, stride_bytes=14336,
        total_tiles=28, is_grouped=True, is_full_row_coalesced=True,
        m_tiles=1, panel_rows=2048, nn_tiles=28, wave_start=0,
    )
    a5_p01_28 = primitive_p01_scaling_bps(ctx_a5_gmm, 28, warm=False)
    assert a5_wave_bps is not None and a5_p01_28 is not None
    assert a5_wave_bps == pytest.approx(a5_p01_28, rel=1e-6)


def test_grouped_wave_projector_preserves_expert_m_n_identity_and_unequal_waves() -> None:
    """Grouped-wave projector preserves (expert, M tile, N offset) identity, empty groups, and tails."""
    rows = (256, 128)
    wave = _group_major_wave_tiles(
        wave_start=0, active_tiles=3, nn_tiles=2,
        row_bytes=256, stride_bytes=512, group_rows=rows, tile_m=128,
    )
    assert [expert_id for expert_id, _, _ in wave] == [0, 0, 0]
    _plan, spans, useful, union_bytes = grouped_wave_address_runs(
        wave_tiles=wave, stride_bytes=512, panel_rows=64, sector_bytes=512,
    )
    assert spans == ((512, 32768),)
    assert useful == 32768 and union_bytes == 32768

    # Empty groups keep exact expert numbering; tail N width and first-M-only visits are preserved.
    sparse_all = _group_major_wave_tiles(
        wave_start=0, active_tiles=6, nn_tiles=2,
        row_bytes=256, stride_bytes=400, group_rows=(256, 0, 128), tile_m=128,
    )
    assert sparse_all == (
        (0, 0, 256), (0, 256, 144), (0, 0, 256), (0, 256, 144), (2, 0, 256), (2, 256, 144),
    )
    sparse_first_m = _group_major_wave_tiles(
        wave_start=0, active_tiles=6, nn_tiles=2,
        row_bytes=256, stride_bytes=400, group_rows=(256, 0, 128), tile_m=128,
        first_m_only=True,
    )
    assert sparse_first_m == ((0, 0, 256), (0, 256, 144), (2, 0, 256), (2, 256, 144))

    # Unequal groups with multi-M-tile expert 0 do not invent extra experts on cold-HBM projection.
    _dur, _rec, ctx = _run_matrix_probe(
        "a3",
        {
            "api": "aclnnGroupedMatmulV4", "m": 128, "n": 512, "k": 64,
            "groups": 2, "dtype": "int8", "output_dtype": "bf16",
        },
    )
    multi_m_bw = primitive_cold_hbm_bps(
        ctx, active_cores=3, row_bytes=256, stride_bytes=512,
        total_tiles=6, is_grouped=True, nn_tiles=2,
        group_rows=(256, 128), tile_m=128, panel_rows=64, wave_start=0,
    )
    distinct_exp_bw = primitive_cold_hbm_bps(
        ctx, active_cores=3, row_bytes=256, stride_bytes=512,
        total_tiles=6, is_grouped=True, nn_tiles=2,
        group_rows=(128, 128, 128), tile_m=128, panel_rows=64, wave_start=0,
    )
    assert multi_m_bw is not None and distinct_exp_bw is not None
    assert multi_m_bw > distinct_exp_bw


def test_quant_matmul_wide_tiling_single_expert_grouped_and_monotonic_m() -> None:
    """Wide quant matmul keeps 256-col tiles, single-expert grouped stays grouped, and M=64->144 is monotonic."""
    # Wide-N/K small-M int8 quant matmul retains multi-round baseN=256 (not forced baseN=128).
    dur_wide, rec_wide, _ = _run_matrix_probe(
        "a3",
        {
            "api": "aclnnQuantBatchMatmulV3", "m": 8, "n": 24576, "k": 6144,
            "dtype": "int8", "output_dtype": "bf16",
        },
    )
    assert rec_wide.tile_n == 256
    assert 295.0 <= dur_wide <= 330.0

    # Single-active-expert grouped_gemm is excluded from dense quant small-M baseN=128 forcing.
    case_a3 = _single_die_case("a3")
    call = build_aclnn_call(
        {
            "api": "aclnnQuantBatchMatmulV3", "m": 16, "n": 4096, "k": 6144,
            "dtype": "int8", "output_dtype": "bf16",
        },
    )
    grouped_ops = tuple(
        replace(op, family="grouped_gemm", metadata=op.metadata + (("declared_group_count", 16),))
        if op.family in {"gemm", "matmul"} else op
        for op in call.ops
    )
    captured: dict[str, object] = {}
    orig_select = MappedMatmul.select

    def _spy(self, context, *p_args, **p_kwargs):
        recipe, record = orig_select(self, context, *p_args, **p_kwargs)
        captured["recipe"] = recipe
        captured["context"] = context
        return recipe, record

    MappedMatmul.select = _spy
    try:
        res_g1 = graph_costs(case_a3, grouped_ops, recipes=call.recipes, isolated=False)
    finally:
        MappedMatmul.select = orig_select
    assert is_dav2201_int8_quant_matmul(captured["context"]) is False
    assert captured["recipe"].tile_n == 256
    assert res_g1["duration_ms"] * 1000.0 <= 70.0

    # Monotonic latency across M=64 -> 65 -> 144 without L2-bypass strided-rate cliff inversion.
    durs = [
        _run_matrix_probe(
            "a3",
            {
                "api": "aclnnQuantBatchMatmulV3", "m": m_rows, "n": 1024, "k": 4096,
                "dtype": "int8", "output_dtype": "bf16",
            },
        )[0]
        for m_rows in (64, 65, 144)
    ]
    assert durs[0] <= durs[1] <= durs[2]
