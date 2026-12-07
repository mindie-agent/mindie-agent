# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for the profiler-native four-layer reconciliation core."""

import ast
from dataclasses import replace
from importlib.util import resolve_name
from math import sqrt
from pathlib import Path
from shlex import split
from sys import stdlib_module_names

import pytest
from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.contracts.reconciliation import (
    LAW5_BUCKETS,
    ExpectedAttentionGeometry,
    ExpectedCollectiveGeometry,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedMatrixGeometry,
    ExpectedRegionSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ExpectedTensorLayout,
    Law5TolerancePolicy,
    ObservedCapturePair,
    ObservedKernelPMU,
    ObservedKernelRecord,
    ObservedNonKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedTraceStep,
    ReconciliationCoreType,
    ReconciliationStepPhase,
    effective_ape_pct,
    error_percent,
    percentile,
)
from mindie_agent.profiler.reconcile import comm_and_host, law5_and_waterfall, layers, op_align
from mindie_agent.profiler.reconcile.comm_and_host import comm_diffs, host_bubble_diff
from mindie_agent.profiler.reconcile.law5_and_waterfall import (
    build_waterfall,
    exposed_buckets,
    grade_accuracy,
    grade_benchmark,
    grade_counterfactual_delta,
    grade_exposed_buckets,
    grade_five_bucket_shares,
    grade_topology_ranks,
    kendall_tau_b,
)
from mindie_agent.profiler.reconcile.layers import (
    UNMAPPED,
    extra_regions,
    index_regions,
    op_residual_summaries,
    reconcile_layers,
    region_for,
    region_kind,
    scoped_query_counts,
    scoped_step_phase,
    select_scoped_window,
)
from mindie_agent.profiler.reconcile.op_align import (
    align_kernels,
    compare_op,
    dense_moe_mismatch,
    extra_op,
    predicted_collective,
)

pytestmark = pytest.mark.tier0

_HW = ExpectedHardwareProfile(
    "Ascend-test", "hw", hbm_read_gbps=12.0, hbm_write_gbps=50.0, hbm_rw_alpha=0.25,
    link_bw_gbps_by_tier=(("d2d_intra_node", 200.0),),
)
_DENSE = ExpectedMatrixGeometry("matmul", 512, 129, 65, 512, "bf16", "bf16")
_GQA = ExpectedAttentionGeometry("fia", "prefill", 4, 8, 2, 64)
_MLA = ExpectedAttentionGeometry("paged_mla", "decode", 2, 8, 1, 64, 64, 96, 32)
ShapePair = tuple[tuple[int, ...], tuple[int, ...]]


def _kernel(
    symbol: str = "MatMulV3", *, key: str = "layer.0.projection", family: str = "matrix",
    core: ReconciliationCoreType = "AIC", start: int = 0, duration: int = 10_000,
) -> ExpectedKernelSpec:
    return ExpectedKernelSpec(
        (0, 0, 0, key), symbol, family, core, start / 1000, duration / 1000, 8.0,
        start, start + duration, duration, 0.6, 0.3, "aic",
    )


def _row(
    name: str = "MatMulV3", *, family: str = "matrix", core: ReconciliationCoreType = "AIC",
    start: int = 0, duration: int = 10_000,
) -> ObservedKernelRecord:
    return ObservedKernelRecord(name, name, core, start, duration / 1000, family=family, duration_ns=duration)


def _align(
    predicted: tuple[ExpectedKernelSpec, ...], *observed: ObservedKernelRecord,
) -> dict[int, int]:
    return align_kernels(predicted, observed, dict.fromkeys(row.occurrence_key for row in predicted))


@pytest.mark.parametrize("module", (op_align, layers, comm_and_host, law5_and_waterfall))
def test_core_imports_stay_within_profiler_and_shared_contracts(module):
    allowed_siblings = {
        mod.__name__ for mod in (op_align, layers, comm_and_host, law5_and_waterfall)
    } | {"mindie_agent.profiler.reconcile.classify", "mindie_agent.profiler.sources.comm_normalize"}
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), module.__package__)
            if name in ("mindie_agent", "mindie_agent.profiler.reconcile"):
                imports.update(f"{name}.{alias.name}" for alias in node.names)
            else:
                imports.add(name)
    assert all(
        name.split(".", 1)[0] in stdlib_module_names
        or name.startswith("mindie_agent.contracts.")
        or name in allowed_siblings
        for name in imports
    )


@pytest.mark.parametrize(
    ("symbol", "name", "expansion", "fuzzy"),
    (
        ("ExactDeviceOp", "ExactDeviceOp", (), False),
        ("aclnnCustomOp", "CustomOp", (), False),
        ("aclnnUnknownOp", "DeviceSpecial", ("DeviceSpecial",), False),
        ("aclnnMm", "MatMulV3", (), True),
    ),
    ids=("exact", "normalized", "expansion", "family"),
)
def test_alignment_phases(symbol: str, name: str, expansion: tuple[str, ...], fuzzy: bool) -> None:
    pred = replace(_kernel(symbol), device_kernel_expansion=expansion)
    obs = _row(name)
    assert _align((pred,), obs) == {0: 0}
    assert compare_op(pred, obs, "body", _HW).fuzzy_match == fuzzy


def test_alignment_prefers_more_matches_then_the_stronger_phase() -> None:
    first = replace(_kernel("aclnnMm"), device_kernel_expansion=("MatMulV3",))
    last = _kernel("Tail", key="tail", family="elementwise")
    rows = (_row("MatMulV3"), _row("Tail", family="elementwise"), _row("aclnnMm"))
    assert _align((first,), *rows) == {0: 2}
    assert _align((first, last), *rows) == {0: 2, 1: 1}
    lane = dict(capture_window_id="capture", device_id=0, stream_id=1)
    assert _align(tuple(replace(item, **lane) for item in (first, last)),
                  *(replace(row, **lane) for row in rows)) == {0: 0, 1: 1}
    candidates = (_row("MatMulV3"), _row("Mm"))
    assert _align((first,), *candidates) == {0: 1}
    expanded = replace(first, device_kernel_expansion=("QuantBatchMatmulV3",))
    assert _align((expanded,), _row(), _row("QuantBatchMatmulV3")) == {0: 1}


@pytest.mark.parametrize(
    ("geometry", "shapes", "formats", "dtypes"),
    (
        (_DENSE, ((488, 65), (65, 129)), ("ND", "ND"), ()),
        (_DENSE, ((488, 65), (9, 5, 16, 16)), ("ND", "FRACTAL_NZ"), ()),
        (replace(_DENSE, dtype_b="int4", n=128), ((488, 65), (65, 16)), ("ND", "ND"), ("BF16", "DT_INT32")),
        (replace(_DENSE, dtype_b="mxfp4", k=64), ((488, 64), (129, 32)), ("ND", "ND"), ("BF16", "UINT8")),
    ),
    ids=("runtime-prefill-m", "nz-padding", "int4-n-packing", "fp4-k-packing"),
)
def test_dense_matrix_geometry(
    geometry: ExpectedMatrixGeometry, shapes: ShapePair, formats: tuple[str, ...], dtypes: tuple[str, ...],
) -> None:
    pred = replace(_kernel(), matrix=geometry)
    obs = replace(_row(), input_shapes=shapes, input_formats=formats, input_dtypes=dtypes)
    assert _align((pred,), obs) == {0: 0}
    wrong_k = replace(_row(), input_shapes=((488, 67), (67, geometry.n)))
    wrong_n = replace(_row(), input_shapes=((488, geometry.k), (geometry.k, 195)))
    assert _align((pred,), wrong_k, wrong_n) == {}
    assert _align((pred,), wrong_k, wrong_n, obs) == {0: 2}


@pytest.mark.parametrize(
    "pred",
    (
        replace(_kernel(), family="router"),
        replace(_kernel(), spec_kind="moe_dispatch"),
        replace(_kernel(), matrix=replace(_DENSE, is_grouped=True)),
        replace(_kernel(), source_logical_ids=("layer.0.router",)),
        _kernel(key="layer.0.router"),
    ),
)
def test_moe_prediction_is_blocked_on_dense_evidence(pred: ExpectedKernelSpec) -> None:
    obs = _row()
    assert dense_moe_mismatch((pred,), (obs,)) == "predicted_moe_observed_dense"
    assert _align((pred,), obs) == {}


def test_dense_prediction_is_blocked_on_observed_moe_evidence() -> None:
    pred = replace(_kernel(), matrix=_DENSE)
    rows = (_row(), _row("MoeTokenUnpermute", family="unknown"))
    assert dense_moe_mismatch((pred,), rows) == "predicted_dense_observed_moe"
    assert _align((pred,), *rows) == {}
    router = replace(pred, source_logical_ids=("layer.0.router",))
    assert _align((router,), *rows) == {0: 0}


def test_grouped_moe_geometry_uses_expert_features_and_ignores_dispatch_rows() -> None:
    grouped = replace(
        _kernel("GroupedMatmulV4", family="grouped_gemm"),
        matrix=replace(_DENSE, variant="grouped_gemm", is_grouped=True),
    )
    row = _row("GroupedMatmulV4", family="grouped_gemm")
    match = replace(row, input_shapes=((19, 65), (8, 129, 65)))
    wrong = replace(row, input_shapes=((19, 65), (8, 130, 65)))
    assert _align((grouped,), wrong) == {}
    assert _align((grouped,), wrong, match) == {0: 1}


@pytest.mark.parametrize(
    ("geometry", "shapes", "bad_key"),
    (
        (_GQA, ((4, 512), (16, 128)), (16, 256)),
        (_MLA, ((2, 8, 128), (16, 96)), (16, 256)),
    ),
    ids=("gqa", "mla"),
)
def test_attention_geometry(
    geometry: ExpectedAttentionGeometry, shapes: ShapePair, bad_key: tuple[int, ...],
) -> None:
    pred = replace(_kernel("FusedInferAttentionScoreV2", family="attention"), attention=geometry)
    row = _row("FusedInferAttentionScoreV2", family="attention")
    match = replace(row, input_shapes=shapes)
    wrong_key = replace(row, input_shapes=(shapes[0], bad_key))
    wrong_query = replace(row, input_shapes=((1, 128), shapes[1]))
    assert _align((pred,), wrong_key, wrong_query) == {}
    assert _align((pred,), wrong_key, wrong_query, match) == {0: 2}


def test_terminal_head_requires_vocab_geometry_and_reserves_matching_rows() -> None:
    head = replace(
        _kernel(key="lm_head", family="logits"),
        matrix=replace(_DENSE, m=1, padded_m=16, n=4096),
    )
    body = _kernel()
    body_row = _row()
    vocab = replace(_row(), input_shapes=((1, 65), (4096, 65)), output_shapes="1,4096")
    anchor = _row("Attention", family="attention")
    wrong_vocab = replace(vocab, output_shapes="1,4097")
    assert _align((body, head), body_row, vocab, anchor, wrong_vocab, vocab) == {0: 0, 1: 4}
    assert _align((head,), vocab, anchor, wrong_vocab) == {}
    scoped_anchor = replace(_row("Custom"), region_id="interior")
    assert align_kernels(
        (head,), (vocab, scoped_anchor), {head.occurrence_key: None}, interior_regions=frozenset({"interior"}),
    ) == {}


def test_compare_op_reports_utilization_abi_blocks_and_floor() -> None:
    layout = ExpectedTensorLayout((1, 65), (1, 65), "ND", "bf16")
    pred = replace(
        _kernel(), inputs=(layout,), traffic_basis="executed_leaf", hbm_read_bytes=6000,
        hbm_write_bytes=35_000, pred_block_num=24, pred_mix_block_num=48,
    )
    obs = replace(
        _row(core="MIX", duration=7500), duration_ns=7499, wait_us=2.0, input_shapes=((1, 66),),
        input_formats=("NZ",), input_dtypes=("FP16",), source_filename="kernel details.csv", source_row_index=6,
        pmu=ObservedKernelPMU(blocks=20, mix_blocks=40, counters=(("mac_ratio", "0.4"), ("fixpipe_ratio", "0.8"))),
    )
    diff = compare_op(pred, obs, "body", _HW)
    read, write = 6000 / (12.0 * 1000), 35_000 / (50.0 * 1000)
    assert diff.obs_mfu == 0.6 * 10.0 / 7.5
    assert diff.obs_mbu == max(read + 0.25 * write, write + 0.25 * read) / 7.5
    assert (diff.pred_mfu, diff.pred_mbu, diff.pred_duration_ns, diff.obs_duration_ns) == (0.6, 0.3, 10_000, 7499)
    assert (diff.ape_pct, diff.signed_bias_pct) == error_percent(10.0, 7.5)
    assert (diff.obs_dominant_pipe, diff.obs_bound_type, diff.pipe_bottleneck_match) == ("aic_fixpipe", "fixpipe", True)
    assert (diff.pred_block_num, diff.pred_mix_block_num, diff.obs_block_num, diff.obs_mix_block_num) == (24, 48, 20, 40)
    assert diff.abi_diff == ("input_shapes", "accelerator_core", "input_formats", "input_dtypes")
    assert diff.l_star_floor_breach
    assert not compare_op(pred, replace(obs, duration_us=8 * 0.95), "body", _HW).l_star_floor_breach
    assert diff.one_click_repro_cmd is not None
    assert split(diff.one_click_repro_cmd)[4:] == ["kernel details.csv", "--occurrence-index", "6", "--hardware", "Ascend-test"]
    assert compare_op(pred, obs, "body", replace(_HW, hbm_rw_alpha=None)).obs_mbu is None
    assert compare_op(replace(pred, traffic_basis="legacy_declared"), obs, "body", _HW).obs_mbu is None

    legacy = replace(pred, start_ns=0, end_ns=0, duration_ns=0)
    missing = compare_op(legacy, None, "body", _HW)
    assert (missing.match_status, missing.pred_duration_ns, missing.pred_block_num, missing.pred_mix_block_num) == (
        "missing_in_silicon", 10_000, 24, 48,
    )
    extra = extra_op(replace(obs, family=None), UNMAPPED)
    assert (extra.match_status, extra.family, extra.obs_mix_block_num, extra.obs_dominant_pipe) == (
        "extra_in_silicon", UNMAPPED, 40, "aic_fixpipe",
    )
    assert error_percent(0.0, 0.0) == (0.0, 0.0)
    assert error_percent(1.0, 0.0) == (None, None)


@pytest.mark.parametrize(
    ("alias", "core", "pipe", "bound"),
    (
        ("mac_ratio", "AIC", "aic_mac", "aic"),
        ("mte1_ratio", "AIC", "aic_mte1", "aic"),
        ("mte2_ratio", "AIC", "aic_mte2", "hbm"),
        ("fixpipe_ratio", "AIC", "aic_fixpipe", "fixpipe"),
        ("vec_ratio", "AIV", "aiv_vec", "aiv"),
        ("mte2_ratio", "AIV", "aiv_mte2", "hbm"),
        ("mte3_ratio", "AIV", "aiv_mte3", "hbm"),
        ("scalar_ratio", "AIV", "aiv_scalar", "aiv"),
    ),
)
def test_compare_op_resolves_pmu_pipes(alias: str, core: ReconciliationCoreType, pipe: str, bound: str) -> None:
    obs = replace(_row(core=core), pmu=ObservedKernelPMU(counters=((alias, "0.7"),)))
    result = compare_op(_kernel(), obs, "body", _HW)
    assert (result.obs_dominant_pipe, result.obs_bound_type) == (pipe, bound)


def test_region_membership_prefers_direct_and_requires_unambiguous_sources() -> None:
    body = ExpectedRegionSpec("body", "latent_attention", 0, 0, ("layer.0.projection",))
    norm = ExpectedRegionSpec("norm", "norm_residual", 0, 0, ("norm",))
    embed = ExpectedRegionSpec("embed", "embedding_table", 1, -1, ("layer.0.projection",))
    by_op = index_regions((body, norm, embed))
    pred = replace(_kernel(), source_logical_ids=("norm",))
    assert region_for(pred, by_op) == body
    lowered = replace(pred, occurrence_key=(0, 0, 0, "fused"))
    assert region_for(lowered, by_op) == norm
    assert region_for(replace(lowered, source_logical_ids=("norm", "layer.0.projection")), by_op) is None
    assert region_for(replace(pred, occurrence_key=(0, 1, 0, "layer.0.projection")), by_op) == embed
    assert (region_kind(body), region_kind(norm), region_kind(embed)) == (
        "attention_mla_dsa", "norm_quant_residual", "embedding_logits",
    )


@pytest.mark.parametrize("housekeeping_name", ("post_update_kernel", "_post_update_kernel"))
def test_extras_need_an_enclosing_window_and_skip_runner_housekeeping(housekeeping_name) -> None:
    rows = (
        _row(start=0), _row(start=1000, duration=500), _row(start=2000, duration=1000),
        _row("extra", start=2500, duration=1000),
        _row(housekeeping_name, start=2600, duration=500),
        _row("sampling", family="sampling", start=2700, duration=500),
        _row("outer_only", start=2800, duration=3000),
        _row(start=4000, duration=1000), _row(start=8000, duration=2000),
        _row("outside", start=10_000, duration=1000),
        replace(_row("marked", start=12_000), region_id="explicit"),
    )
    assert extra_regions(rows, {0: "outer", 2: "inner", 7: "inner", 8: "outer"}) == {
        1: "outer", 3: "inner", 4: UNMAPPED, 5: UNMAPPED, 6: "outer", 9: UNMAPPED, 10: "explicit",
    }


def test_layer_subtotals_and_wrapper_deduplicated_busy_intervals() -> None:
    pred = _kernel(duration=8000)
    compute = _row()
    wrapper = replace(
        _row("hcom_allReduce", family="collective", core="HCCL", start=4600, duration=9000),
        collective_kind="allreduce",
    )
    child = replace(wrapper, name="AivKernel", core_type="AIV", start_ns=5000)
    schedule = _row("schedule", family="hccl_aicpu_schedule", core="AICPU", start=14_000, duration=2000)
    launch = _row("launch", family="elementwise", core="LAUNCH", start=16_000, duration=2000)
    observed = (compute, wrapper, child, schedule, launch)
    region = ExpectedRegionSpec("body", "linear_attention", 0, 1, ("layer.0.projection",))
    matched = compare_op(pred, compute, "body", _HW)
    ops = (matched, *(extra_op(row, "body") for row in observed[1:]))
    result, = reconcile_layers(ops, {"body": region}, observed, dict.fromkeys(range(len(observed)), "body"))
    assert (result.layer_index, result.region_kind, result.matched_count) == (1, "linear_gdn_kda", 1)
    assert (result.pred_subtotal_us, result.obs_subtotal_us, result.pred_share_pct, result.obs_share_pct) == (8, 32, 100, 100)
    assert (result.obs_busy_union_us, result.obs_wall_span_us, result.obs_overlap_saved_us) == (14, 14, 5)
    assert (result.obs_compute_busy_us, result.obs_comm_busy_us) == (10, 9)
    assert result.extra_obs_kernels == ("hcom_allReduce", "AivKernel", "schedule", "launch")

    residual, = op_residual_summaries((*ops, replace(matched, ape_pct=40.0)))
    assert (residual.symbol, residual.family, residual.count) == ("MatMulV3", "matrix", 2)
    assert (residual.p50_ape_pct, residual.p95_ape_pct, residual.max_ape_pct) == (30, 39, 40)


def _plan(*kernels: ExpectedKernelSpec, phase: ReconciliationStepPhase | None = None) -> ExpectedStepPlan:
    return ExpectedStepPlan("origin", "plan", "subgraph", 0, _HW, ExpectedStepSummary(10), kernels, (), phase=phase)


def test_scoped_window_uses_matching_phase_and_query_count() -> None:
    prefill = replace(_kernel("PromptFlashAttention", family="attention"), attention=_GQA)
    decode = replace(prefill, attention=_MLA)
    plan = _plan(prefill)
    assert scoped_step_phase(plan) == "prefill"
    assert scoped_step_phase(_plan(prefill, decode)) == "mixed"
    assert scoped_step_phase(replace(plan, phase="draft")) == "draft"
    assert scoped_query_counts((prefill, decode), "decode") == {2}

    row = _row("PromptFlashAttention", family="attention")
    wrong = replace(row, step=ObservedTraceStep("wrong", "prefill", 8, (0, 10_000)))
    right = replace(row, start_ns=10_000, step=ObservedTraceStep("right", "prefill", 4, (10_000, 20_000)))
    assert select_scoped_window(plan, (wrong, right)) == ((right,), "complete")
    assert select_scoped_window(plan, (wrong,)) == ((wrong,), "query_token_mismatch")
    assert select_scoped_window(plan, (_row(), row)) == ((row,), "partial")
    assert select_scoped_window(plan, (_row(),)) == ((), "unavailable")
    ambiguous = replace(wrong, step=ObservedTraceStep("ambiguous", bounds_ns=(0, 10_000)))
    assert select_scoped_window(plan, (ambiguous,)) == ((), "unavailable")
    embedding = replace(
        _row("aclnnEmbedding", family="embedding"), input_shapes=((100, 64), (2, 2)),
        step=ObservedTraceStep("embedding", "prefill", complete=False),
    )
    assert select_scoped_window(plan, (embedding,)) == ((embedding,), "partial")


def test_scoped_window_groups_interleaved_rows_in_input_order() -> None:
    plan = _plan(phase="decode")
    step_a = ObservedTraceStep("a", "decode", bounds_ns=(0, 30_000))
    step_b = ObservedTraceStep("b", "decode", bounds_ns=(10_000, 20_000))
    a1 = replace(_row("k1", start=20_000), step=step_a, capture_window_id="wA")
    b1 = replace(_row("k2", start=10_000), step=step_b, capture_window_id="wB")
    a2 = replace(_row("k3", start=0), step=step_a, capture_window_id="wA")
    assert select_scoped_window(plan, (a1, b1, a2)) == ((a1, a2), "complete")

    capture_only = replace(a1, step=None)
    assert select_scoped_window(_plan(), (capture_only,)) == ((capture_only,), "partial")


@pytest.mark.parametrize("direction", ("SEND", "recv", "receive"))
def test_directed_collective_prediction(direction: str) -> None:
    group = ExpectedCollectiveGeometry(direction, "pp", "d2d_intra_node", 2)
    assert predicted_collective(replace(_kernel(), spec_kind="collective", collective=group)) == "pp_p2p"
    assert predicted_collective(_kernel("aclnnAllReduce")) == "allreduce"


def test_collective_wire_pressure_overlap_and_rank_evidence() -> None:
    group = ExpectedCollectiveGeometry("allreduce", "tp", "d2d_intra_node", 4)
    pred = replace(
        _kernel("AllReduce", core="HCCL", family="collective", start=5000),
        spec_kind="collective", collective=group, link_bytes=6000,
    )
    row = replace(
        _row("hcom_allReduce", core="HCCL", family="collective", start=6000),
        collective_kind="allreduce", payload_bytes=1000, payload_is_shard=True,
        rank_durations_us=(10, 10, 10, 30), rank_csv_evidence=True,
    )
    expected, observed = (_kernel(), pred), (_row(), row)
    diff, = comm_diffs(expected, observed, {1: 1}, _HW, 5.5)
    assert (diff.collective_kind, diff.fabric_tier, diff.group_size) == ("allreduce", "d2d_intra_node", 4)
    assert (diff.pred_wire_bytes, diff.obs_payload_bytes, diff.wire_bytes_ratio) == (6000, 4000, 1.0)
    assert (diff.pred_total_comm_us, diff.obs_total_comm_us) == (10, 10)
    assert (diff.pred_exposed_comm_us, diff.obs_exposed_comm_us) == (5, 5.5)
    assert (diff.pred_overlap_ratio, diff.obs_overlap_ratio) == (1 - 5 / 10, 1 - 5.5 / 10)
    assert (diff.pred_eff_busbw_gbps, diff.obs_eff_busbw_gbps, diff.link_service_gbps) == (0.6, 0.6, 200)
    assert (diff.rank_straggler_ratio, diff.rank_straggler_rank_count) == (3, 4)

    incomplete = replace(row, rank_durations_us=(10, 30))
    peer = replace(
        _row("hcom_send", core="HCCL", family="collective", start=16_000, duration=4000),
        collective_kind="pp_p2p", wire_bytes=1000,
    )
    first, second = comm_diffs(expected, (_row(), incomplete, peer), {1: 1}, _HW, 99)
    assert first.obs_exposed_comm_us == 6
    assert first.rank_straggler_ratio is None and first.rank_straggler_rank_count is None
    assert (second.obs_exposed_comm_us, second.obs_eff_busbw_gbps, second.obs_payload_bytes) == (4, 0.25, None)


def test_context_parallel_uses_plan_axis_and_observed_wire_kind() -> None:
    group = ExpectedCollectiveGeometry("allgather", "dcp", "d2d_intra_node", 4)
    pred = replace(
        _kernel("AllGather", core="MIX", family="collective"), collective=group,
        spec_kind="collective", link_bytes=3000,
    )
    obs = replace(
        _row("AllGather", core="MIX", family="collective"), collective_kind="allgather", payload_bytes=4000,
    )
    labelled_axis = replace(obs, collective_kind="pcp_dcp")
    assert _align((pred,), labelled_axis) == {0: 0}
    diff, = comm_diffs((pred,), (obs,), {0: 0}, _HW, 10)
    assert (diff.collective_kind, diff.wire_bytes_ratio) == ("pcp_dcp", 1.0)

    assert comm_diffs((replace(pred, link_bytes=0),), (), {}, _HW, 0) == ()
    assert comm_diffs((replace(pred, collective=replace(group, group_size=0)),), (), {}, _HW, 0) == ()


def test_host_bubble_subtracts_exposed_device_wait_and_compares_capture_pair() -> None:
    summary = ExpectedStepSummary(40, exposed_host_bubble_us=12, host_dispatch_work_us=7)
    kernels = (
        _kernel(duration=16_000), _kernel(start=6000, duration=14_000),
        _kernel(start=26_000, duration=9000, core="LAUNCH"),
    )
    observed = (
        replace(_row(start=5000, duration=10_000), wait_us=149),
        replace(_row(start=10_000, duration=15_000), wait_us=171),
        _row(start=30_000, core="LAUNCH"),
    )
    wait = ObservedNonKernelRecord("event_wait", "event", "step", 0, 0, 1, 2, 0, "", 20_000, 10_000)
    records = (
        wait, replace(wait, start_ns=28_000, duration_ns=7000),
        replace(wait, record_kind="sdma", start_ns=40_000),
    )
    accounting = ObservedStepAccounting(50, 20, 25, 0, 30, 8, 18, 0.4, 2)
    graph = ObservedStepBundle(
        "capture://graph", "graph", "model", 0, "aclgraph_full_decode", observed, accounting,
        non_kernel_records=records,
    )
    eager = replace(
        graph, capture_uri="capture://eager", capture_sha256="eager", capture_mode="eager",
        accounting=replace(accounting, wall_span_us=100),
    )
    pair = ObservedCapturePair(eager, graph, pred_eager_step_us=120, pred_aclgraph_step_us=40)
    diff = host_bubble_diff(summary, kernels, graph, pair)
    assert (diff.pred_device_busy_union_us, diff.obs_device_busy_union_us) == (20, 20)
    assert (diff.pred_exposed_host_bubble_us, diff.obs_exposed_host_bubble_us, diff.obs_exposed_device_wait_us) == (12, 20, 10)
    assert (diff.obs_largest_internal_bubble_us, diff.obs_underfeed_bubble_ratio, diff.obs_exposed_aicpu_us) == (18, 0.4, 2)
    assert (diff.pred_host_dispatch_work_us, diff.obs_host_dispatch_gap_us) == (7, 8)
    assert (diff.pred_eager_over_aclgraph_speedup, diff.obs_eager_over_aclgraph_speedup) == (3, 2)
    assert diff.obs_median_wait_time_us == 160
    assert diff.suspected_driver_wait_bias
    assert not host_bubble_diff(summary, kernels, eager, None).suspected_driver_wait_bias
    with pytest.raises(ValueError, match="capture_pair_boundary_mismatch"):
        host_bubble_diff(summary, kernels, replace(graph, rank=1), pair)


@pytest.mark.parametrize(
    ("tier", "threshold"),
    (("tier1_single_op_2pct", 2), ("tier2_in_domain_step_6pct", 6), ("tier3_blind_ood_12pct", 12)),
)
def test_accuracy_tiers_at_and_above_the_limit(tier: AccuracyTier, threshold: int) -> None:
    ranking = ((10.0, 20.0), (20.0, 30.0), (30.0, 40.0))
    verdict = grade_accuracy(tier, ((100.0 + threshold, 100.0),), ranking=ranking)
    assert (verdict.status, verdict.passed, verdict.threshold_pct, verdict.kendall_tau) == (
        "measured", True, threshold, 1.0,
    )
    assert verdict.measured_mape_pct == threshold
    assert not grade_accuracy(tier, ((101.0 + threshold, 100.0),), ranking=ranking).passed


@pytest.mark.parametrize("outlier", (107.0, 106.000000000001))
def test_accuracy_rejects_a_raw_pointwise_breach_with_passing_mape(outlier: float) -> None:
    timings = ((100.0, 100.0),) * 9 + ((outlier, 100.0),)
    verdict = grade_accuracy("tier2_in_domain_step_6pct", timings)
    assert verdict.status == "measured"
    assert verdict.measured_mape_pct == pytest.approx((outlier - 100.0) / 10)
    assert not verdict.passed


def test_accuracy_rejects_a_pointwise_breach_rounded_to_the_limit() -> None:
    verdict = grade_accuracy("tier2_in_domain_step_6pct", ((1060000000000000001, 10**18),))

    assert verdict.measured_mape_pct == 6.0
    assert not verdict.passed


def test_unmeasurable_accuracy_and_kendall_rank_requirements() -> None:
    tier = "tier3_blind_ood_12pct"
    ranking = ((1.0, 2.0), (2.0, 3.0))
    for timings in ((), ((0.0, 0.0), (1.0, 0.0)), ((1e308, 1e-308),)):
        verdict = grade_accuracy(tier, timings, ranking=ranking)
        assert (verdict.status, verdict.passed, verdict.measured_mape_pct, verdict.kendall_tau) == (
            "unmeasurable", False, None, 1.0,
        )
    no_cohort = grade_accuracy(tier, ((0.0, 0.0),))
    assert (no_cohort.status, no_cohort.passed, no_cohort.measured_mape_pct) == ("measured", False, 0.0)
    assert not grade_accuracy("tier1_single_op_2pct", ((1.0, 1.0),), ranking=((1, 2), (2, 1))).passed
    assert kendall_tau_b((1, 1, 2), (1, 2, 3)) == 2 / sqrt(6)
    assert kendall_tau_b((1, 1), (1, 2)) is None
    assert kendall_tau_b((1, 2), (2, 1)) == -1
    assert percentile((10, 2, 4), 0.75) == 7
    assert percentile((), 0.5) is None
    with pytest.raises(ValueError, match="law5_invalid_ranking_cohort"):
        kendall_tau_b((1,), (1, 2))
    with pytest.raises(ValueError, match="law5_duration_invalid"):
        grade_accuracy(tier, ((float("nan"), 10.0),))


def test_exposed_bucket_grades_include_aicpu_and_empty_buckets() -> None:
    summary = ExpectedStepSummary(20, exposed_cube_us=10, exposed_host_bubble_us=4, exposed_aicpu_us=6)
    observed = exposed_buckets(summary)
    assert observed == {"cube": 10, "vector": 0, "hbm": 0, "comm": 0, "aicpu": 6, "host": 4}
    observed["aicpu"] = 0
    verdicts = dict(grade_exposed_buckets(summary, observed, "tier2_in_domain_step_6pct"))
    assert verdicts["aicpu"].status == "unmeasurable"
    assert verdicts["cube"].passed and verdicts["comm"].passed
    del observed["comm"]
    with pytest.raises(ValueError, match="law5_exposed_buckets_incomplete"):
        grade_exposed_buckets(summary, observed, "tier2_in_domain_step_6pct")


def test_law5_shares_counterfactual_topology_and_benchmark_status() -> None:
    exposures = dict.fromkeys(LAW5_BUCKETS, 10.0)
    shares = grade_five_bucket_shares(exposures, dict.fromkeys(LAW5_BUCKETS, 20.0), max_error_pp=0.0)
    assert shares.status == "pass"
    assert shares.predicted_share_pct == tuple((bucket, 20.0) for bucket in LAW5_BUCKETS)
    shifted = {**exposures, "cube": 20.0}
    assert grade_five_bucket_shares(exposures, shifted, max_error_pp=3.0).status == "fail"
    assert grade_five_bucket_shares(exposures, {"cube": 10.0}, max_error_pp=3.0).status == "insufficient_evidence"

    delta = grade_counterfactual_delta("graph", (100.0, 80.0), (100.0, 78.0), atol_us=0.5, rtol_pct=10.0)
    assert (delta.status, delta.predicted_delta_us, delta.observed_delta_us) == ("pass", -20, -22)
    assert grade_counterfactual_delta("tie", (10, 10.25), (10, 10), atol_us=0.25).status == "pass"
    assert grade_counterfactual_delta("missing", None, (100, 90), atol_us=1.0).status == "insufficient_evidence"
    wrong_direction = grade_counterfactual_delta("direction", (10, 11), (10, 9), atol_us=0.1, rtol_pct=300.0)
    assert wrong_direction.status == "fail"

    topologies = grade_topology_ranks({"a": 10, "b": 10.25, "c": 21}, {"b": 12, "a": 12.25, "c": 30}, tie_atol_us=0.25)
    assert (topologies.status, topologies.kendall_tau) == ("pass", 1.0)
    assert topologies.predicted_order == topologies.observed_order == (("a", "b"), ("c",))
    assert grade_topology_ranks({"a": 10, "b": 20}, {"b": 10, "a": 20}).status == "fail"
    assert grade_topology_ranks({"a": 10}, {"a": 10}).status == "insufficient_evidence"

    policy = Law5TolerancePolicy("C")
    assert effective_ape_pct(12, 10, policy) == (20, 5)
    assert effective_ape_pct(22, 20, policy) == (10, 10)
    verdict = grade_benchmark(
        "matched", "model", policy, ((12, 10), (26, 25)),
        share_parity=shares, counterfactual_deltas=(delta,), topology_rank=topologies,
    )
    assert (verdict.status, verdict.sample_count, verdict.median_ape_pct, verdict.p90_ape_pct, verdict.mape_pct) == (
        "pass", 2, 4.5, 4.9, 4.5,
    )
    assert grade_benchmark("empty", "model", policy, ()).status == "insufficient_evidence"
    assert grade_benchmark("empty", "model", policy, (), counterfactual_deltas=(wrong_direction,)).status == "fail"


@pytest.mark.parametrize(
    ("wall_us", "uncovered_us", "idle_error_ns", "flags"),
    (
        (1100.0, 530.0, 0, ()),
        (940.0, 370.0, 0, ("ERROR_CANCELLATION_DETECTED",)),
        (1500.0, 930.0, 0, ("HOST_BUBBLE_BREACH",)),
        (1100.0, 531.0, 1, ("WATERFALL_CONSERVATION_BREACH", "INTEGER_CONSERVATION_BREACH")),
    ),
)
def test_waterfall_conserves_eight_deltas_and_reports_breaches(
    wall_us: float, uncovered_us: float, idle_error_ns: int, flags: tuple[str, ...],
) -> None:
    predicted = (
        _kernel("aclnnMm", duration=100_000),
        _kernel(key="missing", start=100_000, duration=80_000),
        _kernel("AllReduce", key="comm", core="HCCL", start=150_000, duration=100_000),
        _kernel(key="physics", start=250_000, duration=250_000),
    )
    observed = (
        _row(duration=130_000),
        _row("extra", start=100_000, duration=100_000),
        _row("AllReduce", core="HCCL", start=180_000, duration=120_000),
        _row(start=300_000, duration=270_000),
    )
    ops = (
        compare_op(predicted[0], observed[0], "body", _HW),
        extra_op(observed[1], "body"),
        compare_op(predicted[1], None, "body", _HW),
        compare_op(predicted[2], observed[2], "body", _HW),
        compare_op(predicted[3], observed[3], "body", _HW),
    )
    nominal = ExpectedStepSummary(900, 900_000, 500_000, exposed_cube_us=400)
    replay = ExpectedStepSummary(1000, 1_000_000, 500_000 - idle_error_ns, exposed_cube_us=500)
    measured = ObservedStepAccounting(wall_us, 570, 620, 50, uncovered_us)
    result = build_waterfall(nominal, replay, measured, predicted, observed, ops)
    deltas = (
        result.delta1_dvfs_ns, result.delta2_host_bubble_ns, result.delta3_lowering_ns,
        result.delta4_extra_ns, result.delta5_missing_ns, result.delta6_communication_ns,
        result.delta7_matched_physics_ns, result.delta8_overlap_ns,
    )
    assert deltas == (100_000, round(uncovered_us * 1000) - 500_000, 30_000, 100_000, -80_000, 20_000, 20_000, -20_000)
    assert result.waterfall_residual_ns == round((wall_us - uncovered_us - 570) * 1000)
    assert sum(deltas) + result.waterfall_residual_ns == round((wall_us - 900) * 1000)
    assert result.integer_conservation_ns == idle_error_ns
    assert result.flags == flags
    assert result.passed is (not flags)


def test_waterfall_attributes_unmatched_hccl_to_extra() -> None:
    row = replace(_row("AllReduce", family="collective", core="HCCL", duration=20_000), collective_kind="allreduce")
    summary = ExpectedStepSummary(0.0)
    measured = ObservedStepAccounting(20.0, 20.0, 20.0, 0.0, 0.0)
    result = build_waterfall(summary, summary, measured, (), (row,), (extra_op(row, "body"),))
    assert (result.delta4_extra_ns, result.delta6_communication_ns, result.waterfall_residual_ns) == (20_000, 0, 0)
