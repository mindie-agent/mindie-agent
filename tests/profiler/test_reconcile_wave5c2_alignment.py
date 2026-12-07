# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5C2 regressions for capture geometry, native names, and decode structure."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.reconciliation import (
    ExpectedAttentionGeometry,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedMatrixGeometry,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ExpectedTensorLayout,
    ObservedCapturePair,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedTraceStep,
    ReconciliationCoreType,
)
from mindie_agent.core.trace_structure import detect_structure
from mindie_agent.profiler.reconcile import classify, engine, ingest
from mindie_agent.profiler.reconcile.op_align import align_kernels, compare_op

pytestmark = pytest.mark.tier0

_ACCOUNTING = ObservedStepAccounting(0, 0, 0, 0, 0)
_HARDWARE = ExpectedHardwareProfile("Ascend950DT_9582", "hardware", nominal_clock_mhz=1650)
_QKV = ((4, 1, 64, 128), (4, 2048, 8, 128), (4, 2048, 8, 128))
_CAT_PREPARE = "_categorical_prepare_mass_kernel"
_CAT_SAMPLE = "_categorical_sample_kernel"
_BATCH = 4
_HIDDEN = 5120
_VOCAB = 151936
_LAYERS = 3


def _layout(shape: tuple[int, ...]) -> ExpectedTensorLayout:
    return ExpectedTensorLayout(shape, shape, "ND", "bf16")


def _expected(
    symbol: str, family: str, *, core: ReconciliationCoreType = "AIV",
    inputs: tuple[tuple[int, ...], ...] = (),
) -> ExpectedKernelSpec:
    return ExpectedKernelSpec(
        (0, 0, 0, symbol), symbol, family, core, 0, 1, 0, 0, 1000, 1000, 0, 0, "aiv",
        inputs=tuple(map(_layout, inputs)),
    )


def _align(expected: ExpectedKernelSpec, observed: ObservedKernelRecord) -> dict[int, int]:
    return align_kernels((expected,), (observed,), {expected.occurrence_key: None})


@pytest.mark.parametrize(("expected_symbol", "seen_symbol"), (
    ("aclnnFusedInferAttentionScore", "FusedInferAttentionScore"),
    ("aclnnFusedInferAttentionScoreV3", "FusedInferAttentionScore"),
    ("aclnnPagedAttention", "PagedAttention"),
    ("aclnnSparseFlashAttention", "SparseFlashAttention"),
))
@pytest.mark.parametrize("packed", (False, True))
def test_paged_attention_uses_channels_and_preserves_query_geometry(
    expected_symbol: str, seen_symbol: str, packed: bool,
) -> None:
    pred = replace(
        _expected(expected_symbol, "attention", core="MIX", inputs=_QKV),
        attention=ExpectedAttentionGeometry("gqa_decode", "decode", 4, 64, 8, 128),
    )
    pool = (14321, 128, 1024) if packed else (14321, 128, 8, 128)
    query = (4, 8192) if packed else (4, 64, 128)
    obs = ObservedKernelRecord(
        seen_symbol, seen_symbol, "MIX", 0, 1, input_shapes=(query, pool, pool, (4, 32)), family="attention",
    )
    assert _align(pred, obs) == {0: 0}

    invalid_pool = (14321, 128, 512) if packed else (14321, 128, 8, 64)
    assert _align(pred, replace(obs, input_shapes=((4, 128, 64), pool, pool))) == {}
    assert _align(pred, replace(obs, input_shapes=((2, 2, 64, 128), pool, pool))) == {}
    assert _align(pred, replace(obs, input_shapes=((3, 64, 128), pool, pool))) == {}
    assert _align(pred, replace(obs, input_shapes=(query, invalid_pool, pool))) == {}
    assert _align(pred, replace(obs, input_shapes=(query, pool, invalid_pool))) == {}
    if not packed:
        assert _align(pred, replace(obs, input_shapes=(query, pool, (14321, 128, 4, 128)))) == {}
        assert _align(pred, replace(obs, input_shapes=(query, pool, (14321, 128, 8, 1024)))) == {}


@pytest.mark.parametrize("explicit_kv_layouts", (False, True))
def test_paged_attention_matches_padded_aclgraph_query(explicit_kv_layouts: bool) -> None:
    q_layout = replace(_layout((3, 1, 64, 128)), physical_shape=(4, 1, 64, 128))
    inputs = (q_layout, *map(_layout, _QKV[1:])) if explicit_kv_layouts else (q_layout,)
    pred = replace(
        _expected("aclnnFusedInferAttentionScore", "attention", core="MIX"), inputs=inputs,
        attention=ExpectedAttentionGeometry("gqa_decode", "decode", 3, 64, 8, 128),
    )
    pool = (594, 128, 1024)
    for query in ((3, 64, 128), (4, 64, 128), (4, 8192), (2, 2, 64, 128), q_layout.physical_shape):
        assert _align(pred, _launch("FusedInferAttentionScore", inputs=(query, pool, pool), core="MIX")) == {0: 0}
    for query in ((5, 64, 128), (4, 128, 64), (8, 32, 128), (6, 32, 128), (0, 64, 128)):
        assert _align(pred, _launch("FusedInferAttentionScore", inputs=(query, pool, pool), core="MIX")) == {}
    obs = _launch("FusedInferAttentionScore", inputs=((4, 64, 128), pool, pool), core="MIX")
    for invalid in ((), (4, 0, 64, 128)):
        assert _align(replace(pred, inputs=(replace(q_layout, physical_shape=invalid), *inputs[1:])), obs) == {}


@pytest.mark.parametrize("api", ("aclnnQuantMatmulV4", "aclnnQuantMatmulV5"))
@pytest.mark.parametrize(("kind", "name"), (
    ("QuantBatchMatmulV3", "QuantBatchMatmulV3"),
    ("QuantBatchMatmulV3", "aclnnQuantMatmulV4_QuantBatchMatmulV3_QuantBatchMatmulV3"),
    ("N/A", "aclnnQuantMatmulV4_QuantBatchMatmulV3_QuantBatchMatmulV3"),
))
def test_quant_batch_matmul_device_expansion_checks_physical_matrix(api: str, kind: str, name: str) -> None:
    geometry = ExpectedMatrixGeometry("dense_gemm", 3, 1024, 512, 4, "int8", "int8")
    pred = replace(_expected(api, "matrix", core="AIC"), matrix=geometry)
    obs = _launch(kind, name=name, inputs=((4, 512), (512, 1024)), core="AIC")
    assert _align(pred, obs) == {0: 0}
    assert not compare_op(pred, obs, "body", _HARDWARE).fuzzy_match
    assert _align(pred, replace(obs, input_shapes=((3, 512), (512, 1024)))) == {0: 0}
    nz = replace(obs, input_shapes=((4, 512), (32, 32, 16, 32)), input_formats=("ND", "FRACTAL_NZ"))
    assert _align(replace(pred, matrix=replace(geometry, dtype_a="mxfp8", dtype_b="mxfp8")), nz) == {0: 0}
    # Reject mismatched K or N when operand shapes are present; missing shapes remain admissible.
    for shapes in (((4, 256), (256, 1024)), ((4, 512), (512, 2048))):
        assert _align(pred, replace(obs, input_shapes=shapes)) == {}
    assert _align(pred, replace(obs, input_shapes=())) == {0: 0}


@pytest.mark.parametrize("expected_symbol", ("split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_mrope_kernel"))
@pytest.mark.parametrize("seen_symbol", ("split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_simt_kernel"))
def test_fused_qkv_rotary_variants_share_alignment(expected_symbol: str, seen_symbol: str) -> None:
    qkv, q_weight, k_weight = (4, 10240), (128,), (128,)
    expected = _expected(expected_symbol, "norm", inputs=(qkv, q_weight, (), k_weight, (), (3, 4, 128)))
    observed = ObservedKernelRecord(
        seen_symbol, seen_symbol, "AIV", 0, 1, input_shapes=(qkv, q_weight, k_weight, (4, 128)), family="norm",
    )
    assert classify.with_observed_signature(observed).family == "rotary"
    assert classify.classify_observed_kernel_signature(expected_symbol, "") == ("rotary", None)
    assert _align(expected, observed) == {0: 0}
    if expected_symbol != seen_symbol:
        assert _align(expected, replace(observed, input_shapes=((4, 8192), q_weight))) == {}
    for unrelated in ("RmsNorm", "_triton_rope", "_triton_rope_siso"):
        candidate = replace(observed, name=unrelated, kernel_type=unrelated, family=None)
        assert _align(expected, candidate) == {}


@pytest.mark.parametrize("symbol", ("_triton_rope", "_triton_rope_siso", _CAT_PREPARE, _CAT_SAMPLE))
def test_triton_classification(symbol: str) -> None:
    family = "rotary" if "rope" in symbol else "sampling"
    assert classify.classify_observed_kernel_signature(symbol, "N/A") == (family, None)


@pytest.mark.parametrize(("predicted", "observed", "different_stage"), (
    ("aclnnMhcPreSinkhornPremix", "aclnnHcPre_HcPre_HcPre", "HcPost"),
    ("_C_ascend.npu_hc_post", "HcPost", "HcPre"),
))
def test_hyper_connection_stage_classifies_and_aligns(
    predicted: str, observed: str, different_stage: str,
) -> None:
    expected = _expected(predicted, "mhc")
    row = ObservedKernelRecord(observed, "N/A", "AIV", 0, 1, family="elementwise")
    assert classify.classify_observed_kernel_signature(predicted, "") == ("mhc", None)
    assert classify.with_observed_signature(row).family == "mhc"
    assert _align(expected, row) == {0: 0}
    assert _align(expected, replace(row, name=different_stage)) == {}


def _launch(
    kind: str, *, name: str = "", inputs: tuple[tuple[int, ...], ...] = (), outputs: str = "",
    dtypes: tuple[str, ...] = (), core: ReconciliationCoreType = "AIV",
) -> ObservedKernelRecord:
    return classify.with_observed_signature(ObservedKernelRecord(
        name or kind, kind, core, 0, 1, input_shapes=inputs, output_shapes=outputs, input_dtypes=dtypes,
        stream_id=1, device_id=0,
    ))


def _sampler_tail() -> tuple[ObservedKernelRecord, ...]:
    return (
        *(_launch(kind) for kind in ("Cast", "Fill", "Tile", "Transpose", "MaskedFill", "Index", "Range")),
        _launch(_CAT_PREPARE, inputs=((_BATCH, _VOCAB),)),
        _launch(_CAT_SAMPLE),
        _launch("Fill"),
        _launch("_post_update_kernel"),
    )


def _head() -> ObservedKernelRecord:
    return _launch("MatMulV3", inputs=((_BATCH, _HIDDEN), (_VOCAB, _HIDDEN)),
                   outputs=f"{_BATCH},{_VOCAB}", core="MIX")


def _bundle(rows: tuple[ObservedKernelRecord, ...]) -> ObservedStepBundle:
    return ObservedStepBundle(
        "capture://wave5c2", "wave5c2", "model", 0, "aclgraph_full_decode", rows, _ACCOUNTING,
    )


def _plan(*kernels: ExpectedKernelSpec) -> ExpectedStepPlan:
    return ExpectedStepPlan(
        "receipt", "plan", "model", 0, _HARDWARE, ExpectedStepSummary(float(len(kernels))), kernels, (),
        capture_mode="aclgraph_full_decode",
    )


def _timed(rows: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    return tuple(replace(row, start_ns=index * 1000, source_row_index=index) for index, row in enumerate(rows))


@pytest.mark.parametrize("embedding", (False, True))
def test_triton_sampler_tail_is_measured_outside_reconciled_forward(embedding: bool) -> None:
    # Without an embedding boundary, the native iteration and the sampler's
    # vocabulary input still identify the preceding logits projection.
    opening = (_launch("Embedding", inputs=((_VOCAB, _HIDDEN), (_BATCH,)),
                       outputs=f"{_BATCH},{_HIDDEN}", dtypes=("BF16", "INT64")),) if embedding else (
        _launch("AddRmsNormBias", inputs=((_BATCH, _HIDDEN),)),
    )
    prepare = (
        _launch("Range"), _launch("ZerosLike"), _launch("_prepare_pos_seq_lens_kernel", inputs=((_BATCH,),)),
        _launch("_gather_block_tables_kernel"), _launch("_compute_slot_mappings_kernel"),
    ) if embedding else ()
    layer = (_launch("FusedInferAttentionScore", core="MIX"), _launch("SwiGlu"))
    vocab_collective = _launch("AllGather" if embedding else "AllReduce", core="HCCL")
    forward_rows = (*opening, *layer, _head(), vocab_collective)
    iteration = (*prepare, *forward_rows, *_sampler_tail())
    rows = _timed(tuple(
        row if embedding else replace(row, step=ObservedTraceStep(str(step), "decode", _BATCH))
        for step in range(3) for row in iteration
    ))
    bundle = _bundle(rows)
    selection = ingest.select_steady_decode_step(bundle, expected_layers=1, expected_batch_size=_BATCH)
    assert (selection.status, selection.layer_count, selection.candidate_count) == ("selected", 1, 2)
    assert selection.row_indices == tuple(range(len(iteration), 2 * len(iteration)))
    assert selection.forward_device_span_ms == len(forward_rows) / 1000
    assert selection.step_post_forward_ms == len(_sampler_tail()) / 1000

    plan = _plan(*(replace(
        _expected(row.name, row.family or "unknown", core=row.core_type or "AIV"),
        start_us=i, start_ns=i * 1000, end_ns=(i + 1) * 1000,
    ) for i, row in enumerate(forward_rows)))
    report = engine.reconcile_four_layer(plan, bundle, scope="model", step_selection=selection, include_scorecard_3d=False)
    assert [row.match_status for row in report.layer1_ops] == ["matched"] * len(forward_rows)
    assert report.layer4_host_bubble.obs_wall_span_us == len(forward_rows)
    assert report.waterfall is not None and report.waterfall.passed
    assert report.waterfall.delta4_extra_ns == 0
    assert report.waterfall.waterfall_residual_ns == report.waterfall.integer_conservation_ns == 0


def _static_name(index: int, start: str, end: str) -> str:
    return (f"sk_{index}_full_model_start_static_kernel_{start}_{'a' * 64}_123_d0__kernel0"
            f"_end_static_kernel_{end}_{'b' * 64}_123_d0__kernel0")


def _superkernel_iteration(routed: bool = False) -> tuple[ObservedKernelRecord, ...]:
    hidden = (_BATCH, _HIDDEN)
    intermediate = 25600
    expansion = (_BATCH, 2 * intermediate)
    activated = (_BATCH, intermediate)
    weights: tuple[tuple[int, ...], tuple[int, ...]] = ((2 * intermediate, _HIDDEN), (_HIDDEN, intermediate))
    if routed:
        experts, dispatched, intermediate = 128, 32, 768
        weights = ((experts, _HIDDEN, 2 * intermediate), (experts, intermediate, _HIDDEN))
        expansion, activated = (dispatched, 2 * intermediate), (dispatched, intermediate)
    ffn_outputs = (hidden, expansion, activated, (activated[0], _HIDDEN))
    embed = _launch(
        "SuperKernel", name=_static_name(390, "Cast", "MatMulV3"), core="MIX",
        inputs=((_BATCH,), (_VOCAB, _HIDDEN), (_BATCH,), hidden, (_HIDDEN,), hidden, (10240, _HIDDEN)),
        outputs=f"{_BATCH};{_BATCH},{_HIDDEN};{_BATCH},{_HIDDEN};{_BATCH},1;{_BATCH},10240",
        dtypes=("INT32", "DT_BF16", "INT64", "DT_BF16", "DT_BF16", "DT_BF16", "DT_BF16"),
    )
    scatter = _launch("SuperKernel", name=_static_name(391, "ScatterPaKvCache", "ScatterPaKvCache"),
                      inputs=((4096,), (138412032,), (_BATCH,), (4096,), (138280960,)))
    attention = _launch("FusedInferAttentionScore", inputs=((_BATCH, 64, 128), (528, 128, 1024), (528, 128, 1024)),
                        core="MIX")
    layers = tuple(
        _launch(
            "SuperKernel", name=_static_name(392 + i, "MatMulV3", "MatMulV3" if i + 1 < _LAYERS else "AddRmsNormBias"),
            core="MIX", inputs=((_BATCH, 8192), (_HIDDEN, 8192), hidden, hidden, (_HIDDEN,), (),
                                hidden, weights[0], expansion, activated, weights[1]),
            outputs=";".join(",".join(map(str, shape)) for shape in ffn_outputs),
        )
        for i in range(_LAYERS)
    )
    return (
        _launch("_prepare_pos_seq_lens_kernel", inputs=((_BATCH,),)),
        embed, *(row for fused in layers for row in (scatter, attention, fused)),
        _launch("Index", inputs=(hidden,), outputs=f"{_BATCH},{_HIDDEN}"), _head(), *_sampler_tail(),
    )


def _write_capture(path: Path, rows: tuple[ObservedKernelRecord, ...], receipt: str) -> None:
    header = (
        "Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)", "Input Shapes", "Input Data Types",
        "Output Shapes", "Stream ID", "Model ID",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        receipt_header = (
            "SuperKernel Region ID", "SuperKernel ABI Symbol", "Compiler Revision", "CompilerReceiptSha256",
        )
        dcci_header = () if receipt == "missing_dcci" else ("DcciAfterKernelEnd",)
        writer.writerow((*header, *receipt_header, *dcci_header) if receipt != "missing" else header)
        for row in rows:
            desc = ";".join(",".join(map(str, shape)) for shape in row.input_shapes or ())
            raw_core = "MIX_AIC" if row.core_type == "MIX" else "AI_VECTOR_CORE"
            values: tuple[str | int | float, ...] = (
                row.name, row.kernel_type, raw_core, row.start_ns / 1000, row.duration_us, desc,
                ";".join(row.input_dtypes), row.output_shapes, row.stream_id, "61",
            )
            proof = ("region", row.name, "compiler", "a" * 64 if receipt != "bad_digest" else "invalid")
            if classify.is_superkernel(row) and receipt != "missing":
                values = (*values, *proof)
                if dcci_header:
                    values = (*values, ".*")
            writer.writerow(values)


@pytest.mark.parametrize("receipt", ("valid", "missing", "missing_dcci", "bad_digest"))
def test_superkernel_decode_structure_and_compiler_gate(tmp_path: Path, receipt: str) -> None:
    decode = _superkernel_iteration()
    prepare = _launch("_prepare_prefill_inputs_kernel", inputs=((_BATCH,),))
    prefill = (prepare, *decode)
    path = tmp_path / "kernel_details.csv"
    _write_capture(path, _timed(prefill + decode * 3), receipt)
    rows = ingest.read_kernel_details(path, rank_csvs=())
    bundle = _bundle(rows)
    structure = detect_structure(ingest.structure_event_for_kernel(i, row) for i, row in enumerate(rows))
    assert (structure.layer_count, structure.complete_forward_count) == (_LAYERS, 4)
    assert all(item.endpoint == "lm_head" for item in structure.forwards)

    selection = ingest.select_steady_decode_step(bundle, expected_layers=_LAYERS, expected_batch_size=_BATCH)
    assert (selection.status, selection.selected_step_index, selection.candidate_count) == ("selected", 2, 2)
    assert (selection.layer_count, selection.observed_query_tokens) == (_LAYERS, _BATCH)
    assert selection.step_post_forward_ms == len(_sampler_tail()) / 1000

    kernels = tuple(
        replace(_expected(row.name, "super_kernel", core=row.core_type or "AIV"),
                superkernel_admission=classify.superkernel_evidence(row))
        for row in rows[:len(prefill)] if classify.is_superkernel(row)
    )
    if receipt == "valid":
        assert all(kernel.superkernel_admission is not None for kernel in kernels)
        report = engine.reconcile_four_layer(_plan(*kernels), bundle, scope="model", step_selection=selection)
        assert any(row.match_status == "matched" and row.family == "super_kernel" for row in report.layer1_ops)
    else:
        with pytest.raises(engine.ReconciliationCapabilityGap, match="missing or invalid compiler receipt") as error:
            engine.reconcile_four_layer(_plan(), bundle, scope="model", step_selection=selection)
        assert error.value.code == "reconciliation_superkernel_unmodeled"


def test_unmodeled_superkernel_is_rejected_in_paired_aclgraph_capture(tmp_path: Path) -> None:
    row = _launch("RmsNorm")
    plan = replace(_plan(_expected(row.name, "norm")), capture_mode="eager")
    graph = replace(_bundle((row,)), accounting=ObservedStepAccounting(1, 1, 1, 0, 0))
    eager = replace(graph, capture_uri="capture://eager", capture_sha256="eager", capture_mode="eager")
    pair = ObservedCapturePair(eager, graph, pred_eager_step_us=1, pred_aclgraph_step_us=1)

    report = engine.reconcile_four_layer(plan, eager, scope="model", paired_captures=pair)
    assert report.layer4_host_bubble.obs_eager_over_aclgraph_speedup == 1

    name = "sk_12_MatMulV3_AddRmsNormBias"
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Type,Task Type,Task Start Time(us),Duration(us),SuperKernel Region ID,SuperKernel ABI Symbol,"
        "Compiler Revision,Compiler Receipt SHA256,DCCI After Kernel End\n"
        f"{name},{name},MIX_AIC,0,1,layer0,{name},unknown-compiler,{'a' * 64},.*\n",
        encoding="utf-8",
    )
    forged_row, = ingest.read_kernel_details(path, rank_csvs=())
    assert classify.superkernel_evidence(forged_row) is not None
    forged_pair = replace(pair, aclgraph=replace(graph, kernels=(forged_row,)))

    with pytest.raises(engine.ReconciliationCapabilityGap, match="no matching physical region") as error:
        engine.reconcile_four_layer(plan, eager, scope="model", paired_captures=forged_pair)
    assert error.value.code == "reconciliation_superkernel_unmodeled"


def test_paired_aclgraph_can_reuse_verified_primary_superkernel_capture(tmp_path: Path) -> None:
    name = "sk_12_MatMulV3_AddRmsNormBias"
    path = tmp_path / "kernel_details.csv"
    _write_capture(path, (_launch(name, core="MIX"),), "valid")
    row, = ingest.read_kernel_details(path, rank_csvs=())
    admission = classify.superkernel_evidence(row)
    assert admission is not None
    plan = _plan(replace(_expected(name, "super_kernel", core="MIX"), superkernel_admission=admission))
    graph = replace(_bundle((row,)), accounting=ObservedStepAccounting(1, 1, 1, 0, 0))
    eager = replace(
        graph, capture_uri="capture://eager", capture_sha256="eager", capture_mode="eager",
        kernels=(replace(_launch("RmsNorm"), duration_us=2),), accounting=ObservedStepAccounting(2, 2, 2, 0, 0),
    )
    pair = ObservedCapturePair(eager, replace(graph), 2, 1)

    report = engine.reconcile_four_layer(plan, graph, scope="model", paired_captures=pair)
    assert report.layer4_host_bubble.obs_eager_over_aclgraph_speedup == 2
    assert report.layer1_ops[0].match_status == "matched"

    for other in (
        replace(graph, capture_uri="capture://other", capture_sha256="other"),
        replace(graph, kernels=(replace(row, task_id=42),)),
    ):
        with pytest.raises(engine.ReconciliationCapabilityGap, match="no matching physical region") as error:
            engine.reconcile_four_layer(plan, graph, scope="model", paired_captures=replace(pair, aclgraph=other))
        assert error.value.code == "reconciliation_superkernel_unmodeled"


def test_cache_only_superkernel_cannot_supply_a_layer_exit() -> None:
    rows = _timed(tuple(
        row for row in _superkernel_iteration()
        if "_start_static_kernel_MatMulV3_" not in row.name
    ))
    selection = ingest.select_steady_decode_step(_bundle(rows), expected_layers=_LAYERS)
    assert selection.status == "unavailable"
    assert ingest.select_steady_decode_step(
        _bundle(_timed((_launch("_prepare_prefill_inputs_kernel", inputs=((_BATCH,),)), *rows))),
    ).reason == "prefill_only"


def test_superkernel_routed_ffn_and_recurrent_mixer_keep_distinct_layer_cycles() -> None:
    iteration = _superkernel_iteration(routed=True)
    first_attention = next(i for i, row in enumerate(iteration) if row.kernel_type == "FusedInferAttentionScore")
    recurrent = _launch(
        "SuperKernel", name=_static_name(530, "RecurrentGatedDeltaRule", "RecurrentGatedDeltaRule"), core="MIX",
    )
    iteration = (*iteration[:first_attention], recurrent, *iteration[first_attention + 1:])
    rows = _timed(iteration * 3)
    selection = ingest.select_steady_decode_step(_bundle(rows), expected_layers=_LAYERS, expected_batch_size=_BATCH)
    assert (selection.status, selection.layer_count, selection.candidate_count) == ("selected", _LAYERS, 2)
