# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for Phase-H device symbols and decode ownership."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import (
    AmbiguousObservedBatchGeometry,
    ExpectedAttentionGeometry,
    ExpectedCollectiveGeometry,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedMatrixGeometry,
    ExpectedTensorLayout,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ReconciliationCoreType,
)
from mindie_agent.profiler.reconcile import classify, ingest
from mindie_agent.profiler.reconcile.comm_and_host import comm_diffs
from mindie_agent.profiler.reconcile.op_align import align_kernels, compare_op

pytestmark = pytest.mark.tier0

_BATCH = 4
_HIDDEN = 6144
_VOCAB = 154880
_HARDWARE = ExpectedHardwareProfile("Ascend910B3", "hardware")


def _row(
    kind: str, shapes: tuple[tuple[int, ...], ...] = (), *, name: str | None = None,
    output: str = "", core: ReconciliationCoreType = "AIV",
) -> ObservedKernelRecord:
    return classify.with_observed_signature(ObservedKernelRecord(
        name or kind, kind, core, 0, 1, input_shapes=shapes or None, output_shapes=output,
    ))


def _timed(*rows: ObservedKernelRecord) -> tuple[ObservedKernelRecord, ...]:
    return tuple(replace(row, start_ns=i * 1000, source_row_index=i) for i, row in enumerate(rows))


def _bundle(rows: tuple[ObservedKernelRecord, ...]) -> ObservedStepBundle:
    return ObservedStepBundle(
        "capture://wave5c2-closeout", "capture", "model", 0, "aclgraph_full_decode", rows,
        ObservedStepAccounting(0, 0, 0, 0, 0),
    )


def _pred(symbol: str, family: str, core: ReconciliationCoreType = "AIV") -> ExpectedKernelSpec:
    return ExpectedKernelSpec((0, 0, 0, symbol), symbol, family, core, 0, 1, 0, 0, 1000, 1000, 0, 0, "aiv")


def _align(predicted: tuple[ExpectedKernelSpec, ...], *rows: ObservedKernelRecord) -> dict[int, int]:
    return align_kernels(predicted, rows, {kernel.occurrence_key: None for kernel in predicted})


def _embedding() -> ObservedKernelRecord:
    return replace(_row("Embedding", ((_VOCAB, _HIDDEN), (_BATCH,)), output=f"{_BATCH},{_HIDDEN}"),
                   input_dtypes=("BF16", "INT64"))


@pytest.mark.parametrize("commit", (False, True))
def test_pipeline_handoff_owns_both_sends_and_excludes_only_return_broadcast(commit: bool) -> None:
    prepare = _row("_prepare_pos_seq_lens_kernel", ((_BATCH,),))
    intra_stage = _row("hcom_broadcast_", name="hcom_broadcast__100_0_1", core="HCCL")
    send = _row("hcom_send_", name="hcom_send__105_4_1", core="HCCL")
    return_broadcast = replace(
        _row("hcom_broadcast_", name="hcom_broadcast__654_4_1", core="HCCL"), duration_us=36_300,
    )
    broadcast_device = replace(return_broadcast, name="AivKernel")
    second_send = replace(send, name="hcom_send__105_5_1", stream_id=7)
    tail = (_embedding(), _row("RmsNorm", ((_BATCH, _HIDDEN),)), _row("_post_update_kernel")) if commit else ()
    rows = _timed(
        prepare, _embedding(), _row("FusedInferAttentionScore"), intra_stage, _row("SwiGlu"),
        send, return_broadcast, broadcast_device, second_send, *tail,
    )
    selection = ingest.select_steady_decode_step(_bundle(rows), expected_layers=1)
    assert selection.status == "selected"
    assert selection.row_indices == (0, 1, 2, 3, 4, 5, 8)
    assert selection.end_ns == 9000
    assert selection.forward_device_span_ms == 0.008
    assert selection.step_post_forward_ms == 0
    assert tuple(row.source_row_index for row in ingest.model_forward_rows(rows)) == (1, 2, 3, 4, 5, 8)


def test_pipeline_send_in_next_runner_window_does_not_complete_prior_step() -> None:
    prepare = _row("_prepare_pos_seq_lens_kernel", ((_BATCH,),))
    rows = _timed(
        prepare, _embedding(), _row("FusedInferAttentionScore"), _row("SwiGlu"),
        prepare, _row("hcom_send_", core="HCCL"), _row("_post_update_kernel"),
    )
    selection = ingest.select_steady_decode_step(_bundle(rows), expected_layers=1)
    assert (selection.status, selection.reason) == ("unavailable", "truncated_layer_cycle")


def test_direct_peer_pipeline_matches_direction_and_communicator_sequence() -> None:
    pred_send = replace(
        _pred("HcclSend", "pp_p2p"), spec_kind="collective",
        collective=ExpectedCollectiveGeometry("direct_peer", "pp", "d2d_intra_node", 2), link_bytes=2048,
    )
    next_send = replace(
        pred_send, occurrence_key=(0, 0, 1, "send_residual"), start_ns=1000, end_ns=2000,
    )
    pred_recv = replace(
        pred_send, aclnn_symbol="HcclRecv", occurrence_key=(0, 1, 0, "recv"), start_ns=2000, end_ns=3000,
    )
    # The device streams overlap and the second send starts first.
    rows = ingest.capture_device_rows(_bundle(_timed(
        _row("hcom_send_", name="hcom_send__645_7_1", core="HCCL"),
        _row("hcom_send__645_6_1", core="HCCL"),
        _row("hcom_receive_", name="hcom_receive__646_0_1", core="HCCL"),
    )))[0]
    predicted = (pred_send, next_send, pred_recv)
    alignment = _align(predicted, *rows)
    assert alignment == {0: 1, 1: 0, 2: 2}
    assert _align((pred_send,), rows[2]) == {}
    comm, = comm_diffs(predicted, rows, alignment, _HARDWARE, 3)
    assert (comm.collective_kind, comm.group_size, comm.pred_wire_bytes) == ("pp_p2p", 2, 6144)


def test_body_geometry_uses_hidden_state_entries_and_preserves_ragged_evidence() -> None:
    hidden, head = (_BATCH, _HIDDEN), (32, 128)
    norm = _row("AddRmsNorm", (hidden, hidden, (_HIDDEN,)))
    rows = (
        _embedding(), norm, _row("MatMulV3", (hidden, (1024, _HIDDEN))),
        _row("RmsNorm", (head, (128,))), _row("Slice", ((32, _HIDDEN),)),
        _row("ClipByValueV2", ((32, 3072),)), _row("FusedInferAttentionScore"),
    )
    assert ingest.extract_observed_body_rows(rows) == _BATCH
    ragged = replace(norm, input_shapes=((3, _HIDDEN), (3, _HIDDEN), (_HIDDEN,)))
    with pytest.raises(AmbiguousObservedBatchGeometry) as exc:
        ingest.extract_observed_body_rows((*rows[:2], ragged, *rows[2:]))
    assert exc.value.body_rows == (3, 4)


def test_opaque_superkernel_decode_has_an_explicit_capability_reason() -> None:
    prepare = _row("_prepare_pos_seq_lens_kernel", ((_BATCH,),))
    head = _row("MatMulV3", ((_BATCH, _HIDDEN), (_VOCAB, _HIDDEN)), output=f"{_BATCH},{_VOCAB}")
    commit = _row("_post_update_kernel")
    prefill = (
        _row("_prepare_prefill_inputs_kernel", ((_BATCH,),)), prepare, _embedding(),
        _row("PromptFlashAttention"), _row("SwiGlu"), head, commit,
    )
    fused = _row("N/A", name="SuperKernel", core="MIX")
    selection = ingest.select_steady_decode_step(
        _bundle(_timed(*prefill, prepare, _embedding(), fused, head, commit)), expected_layers=1,
    )
    assert (selection.status, selection.reason) == ("unavailable", "superkernel_unmodeled")

    plain = (
        prepare, _embedding(), _row("HcPre"), _row("QuantBatchMatmulV3"), _row("FusedInferAttentionScore"),
        _row("layer_norm_gated_fwd_kernel"), _row("HcPost"), _row("SwiGlu"), head, commit,
    )
    selected = ingest.select_steady_decode_step(_bundle(_timed(*plain)), expected_layers=1)
    assert (selected.status, selected.layer_count) == ("selected", 1)


@pytest.mark.parametrize("family", ("gemm", "gate_up_projection", "down_projection"))
def test_quant_matmul_v3_checks_packed_and_full_width_weight_geometry(family: str) -> None:
    matrix = ExpectedMatrixGeometry("dense_gemm", 2, 2048, 7168, 16, "int8", "int4")
    pred = replace(_pred("aclnnQuantMatmulV5", family, "MIX"), matrix=matrix)
    row = replace(_row(
        "QuantBatchMatmulV3", ((2, 7168), (64, 448, 16, 32), (2048,), (2,)),
        name="aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", output="2,2048", core="MIX",
    ), input_formats=("ND", "FRACTAL_NZ"), input_dtypes=("INT8", "INT8"))
    packed = replace(row, input_shapes=((2, 7168), (32, 448, 16, 32)))
    fp8 = replace(row, input_dtypes=("DT_FLOAT8_E4M3FN", "DT_FLOAT8_E4M3FN"))
    assert _align((pred,), row) == {0: 0}
    assert _align((pred,), packed) == {0: 0}
    assert _align((replace(pred, matrix=replace(matrix, dtype_a="fp8_e4m3", dtype_b="fp8_e4m3")),), fp8) == {0: 0}
    assert _align((pred,), replace(row, output_shapes="2,4096")) == {}
    assert _align((pred,), replace(row, input_shapes=((2, 7168), (128, 448, 16, 32)))) == {}


@pytest.mark.parametrize(("kind", "api", "shapes", "formats"), (
    ("GroupedMatmulSwigluQuant", "aclnnGroupedMatmulSwigluQuant",
     ((32, 7168), (64, 128, 448, 16, 32), (64, 4096), (32,), (64,)), ("ND", "FRACTAL_NZ")),
    ("GroupedMatmulSwigluQuantV2", "aclnnGroupedMatmulSwigluQuantWeightNzV2",
     ((32, 7168), (32,), (64,), (64, 64, 448, 16, 64), (64, 4096), (64, 4096)),
     ("ND", "ND", "ND", "FRACTAL_NZ")),
))
def test_grouped_swiglu_native_and_causal_epilogue_expansion(
    kind: str, api: str, shapes: tuple[tuple[int, ...], ...], formats: tuple[str, ...],
) -> None:
    matrix = ExpectedMatrixGeometry("grouped_gemm", 4, 4096, 7168, 16, "int8", "int4", is_grouped=True)
    captured = replace(_row(kind, shapes, output="32,2048;32", core="MIX"), input_formats=formats)
    fused = replace(_pred(api, "grouped_gemm", "MIX"), matrix=replace(matrix, variant="grouped_swiglu_quant"))
    assert _align((fused,), captured) == {0: 0}
    assert not compare_op(fused, captured, "body", _HARDWARE).fuzzy_match
    gate = replace(_pred("aclnnGroupedMatmulV4", "grouped_gemm", "AIC"), matrix=matrix)
    epilogue = replace(_pred("aclnnSwiGluQuant", "quantize"), causal_predecessors=(gate.occurrence_key,))
    assert _align((gate,), captured) == {}
    assert _align((gate, epilogue), captured) == {0: 0}
    assert _align((gate, epilogue), replace(captured, output_shapes="32,4096;32")) == {}
    quant = replace(
        epilogue, aclnn_symbol="aclnnDynamicMxQuant",
        inputs=(ExpectedTensorLayout((32, 4096), (32, 4096), "ND", "bf16"),),
    )
    down = replace(
        gate, occurrence_key=(0, 0, 0, "down"), matrix=replace(matrix, n=7168, k=2048),
        causal_predecessors=(quant.occurrence_key,),
    )
    assert _align((gate, quant, down), captured) == {0: 0}


@pytest.mark.parametrize(("predicted", "observed", "family"), (
    ("torch_npu.npu_dynamic_quant", "AscendQuantV2", "quant"),
    ("aclnnAddRmsNormDynamicQuantV2", "AddRmsNormQuant", "norm"),
    ("aclnnSwiGluQuant", "DequantSwigluQuant", "quant"),
    ("aclnnDynamicMxQuant", "DynamicMxQuant", "quant"),
    ("aclnnQuantLightningIndexerV2", "LightningIndexer", "sparse_indexer"),
    ("aclnnInnerLightningIndexerV2", "QuantLightningIndexer", "sparse_indexer"),
    ("aclnnLightningIndexer", "FusedLightningIndexerManage", "sparse_indexer"),
))
def test_quant_and_indexer_symbol_alignment(predicted: str, observed: str, family: str) -> None:
    pred = replace(_pred(predicted, family), inputs=(ExpectedTensorLayout((4, 64), (4, 64), "ND", "bf16"),))
    row = _row(observed, ((4, 64), (64,)))
    assert row.family == family
    assert _align((pred,), row) == {0: 0}
    assert not compare_op(pred, row, "body", _HARDWARE).fuzzy_match


def test_ascend_quant_preserves_token_axis_when_attention_heads_are_flattened() -> None:
    layout = ExpectedTensorLayout((4, 8, 128), (4, 8, 128), "ND", "bf16")
    pred = replace(_pred("torch_npu.npu_dynamic_quant", "quantize"), inputs=(layout,))
    row = _row("AscendQuantV2", ((4, 1024), (1024,), (1024,)))
    assert _align((pred,), row) == {0: 0}
    assert _align((pred,), replace(row, input_shapes=((8, 512),))) == {}


@pytest.mark.parametrize(("api", "native"), (
    ("aclnnFusedInferAttentionScore", "FusedScatterCopySparseFlashAttention"),
    ("aclnnKvQuantSparseFlashAttention", "SparseFlashAttentionVllm"),
    ("aclnnSparseFlashAttention", "FlashMla"),
    ("aclnnSparseFlashAttention", "SparseFlashAttention"),
))
def test_sparse_attention_symbol_alignment_keeps_mla_geometry(api: str, native: str) -> None:
    geometry = ExpectedAttentionGeometry("mla_decode", "decode", 1, 64, 1, 576, 512, 128, 64)
    pred = replace(_pred(api, "attention", "MIX"), attention=geometry)
    row = _row(native, ((1, 64, 512), (648, 128, 1, 512), (648, 128, 1, 512)), core="MIX")
    assert row.family in {"attention", "mla"}
    assert _align((pred,), row) == {0: 0}
    assert not compare_op(pred, row, "body", _HARDWARE).fuzzy_match
    assert _align((pred,), replace(row, input_shapes=((1, 32, 512),))) == {}
    scatter = _pred("_C_ascend.npu_scatter_pa_kv_cache", "cache_store", "MIX")
    assert _align((scatter,), row) == {}


@pytest.mark.parametrize(("c0", "dtype"), ((32, "INT8"), (16, "DT_BF16"), (16, "FP16")))
@pytest.mark.parametrize("explicit_layouts", (False, True))
def test_fia_accepts_paged_nz_tiles_and_checks_kv_heads(c0: int, dtype: str, explicit_layouts: bool) -> None:
    geometry = ExpectedAttentionGeometry("gqa_decode", "decode", 4, 8, 2, 128)
    q, kv = (4, 8, 128), (17634, 2, 128 // c0, 128, c0)
    pred = replace(_pred("aclnnFusedInferAttentionScore", "attention", "MIX"), attention=geometry)
    if explicit_layouts:
        logical_kv = (512, 2, 128)
        cache_layout = ExpectedTensorLayout(logical_kv, logical_kv, "ND", dtype)
        pred = replace(pred, inputs=(ExpectedTensorLayout(q, q, "ND", "bf16"), cache_layout, cache_layout))
    row = replace(_row("FusedInferAttentionScore", (q, kv, kv), core="MIX"),
                  input_formats=("ND", "FRACTAL_NZ", "FRACTAL_NZ"), input_dtypes=("DT_BF16", dtype, dtype))
    assert _align((pred,), row) == {0: 0}
    assert _align((pred,), replace(row, input_shapes=(q, (17634, 4, *kv[2:]), kv))) == {}
    assert _align((pred,), replace(row, input_shapes=(q, (17634, 2, 1, 128, c0), kv))) == {}
    assert _align((pred,), replace(row, input_shapes=(q, kv, (17634, 4, *kv[2:])))) == {}


@pytest.mark.parametrize("query_width", (128, 192))
def test_fia_matches_unabsorbed_mla_against_single_latent_head_plan(query_width: int) -> None:
    tokens, heads, nope, rope = 477, 4, 128, 64
    geometry = ExpectedAttentionGeometry("mla_prefill", "prefill", tokens, heads, 1, nope + rope, 512, nope, rope)
    q, kv = (tokens, heads, query_width), (tokens, heads, nope)
    operands = ((tokens, heads * (nope + rope)), (152640,), (tokens, 1024))
    pred = replace(_pred("aclnnFusedInferAttentionScore", "attention", "MIX"),
                   attention=geometry, inputs=tuple(ExpectedTensorLayout(shape, shape, "ND", "bf16") for shape in operands))
    row = _row("FusedInferAttentionScore", (q, kv, kv), core="MIX")
    assert _align((pred,), row) == {0: 0}
    assert _align((pred,), replace(row, input_shapes=(q, (tokens, heads * 2, nope), kv))) == {}
    assert _align((pred,), replace(row, input_shapes=(q, kv, (tokens + 1, heads, nope)))) == {}
    assert _align((pred,), replace(row, input_shapes=((1, heads, query_width), kv, kv))) == {}


@pytest.mark.parametrize("native", ("ChunkKdaFwdPrepare", "ChunkKdaFwdFinalize"))
def test_chunk_kda_prefill_matches_native_stages(native: str) -> None:
    pred = _pred("chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda", "recurrent_scan", "MIX")
    row = _row(native, core="AIC" if native.endswith("Finalize") else "MIX")
    assert row.family == "kda"
    assert _align((pred,), row) == {0: 0}
    assert not compare_op(pred, row, "body", _HARDWARE).fuzzy_match
    assert _align((replace(pred, aclnn_symbol="chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),), row) == {}


@pytest.mark.parametrize(("api", "name", "kind", "family"), (
    ("aclnnLayerNorm", "aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3", "LayerNormV3", "norm"),
    ("aclnnLayerNorm", "aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4", "LayerNormV4", "norm"),
    ("_C_ascend.npu_scatter_pa_kv_cache", "ScatterPaCache", "ScatterPaCache", "cache_store"),
    ("_C_ascend.npu_scatter_pa_kv_cache", "aclnnScatterNdUpdateSk_ScatterNdUpdateSkAiCore_ScatterNdUpdateSk",
     "ScatterNdUpdateSk", "cache_store"),
    ("_C_ascend.npu_scatter_pa_kv_cache", "KvRmsNormRopeCache", "KvRmsNormRopeCache", "cache_store"),
    ("torch_npu.npu_rotary_mul", "InterleaveRope", "InterleaveRope", "rotary"),
))
def test_dsv32_native_launches_have_explicit_expansions(api: str, name: str, kind: str, family: str) -> None:
    payload = ExpectedTensorLayout((2, 128), (2, 128), "ND", "bf16")
    shapes = ((2, 128), (128,))
    expected_family = family
    if kind == "ScatterNdUpdateSk":
        shapes = ((65664, 128), (2, 1), (2, 128))
    elif kind == "KvRmsNormRopeCache":
        expected_family = "kv_compress_epilog"
        shapes = ((2, 1, 1, 576), (512,), (2, 1, 1, 64), (2, 1, 1, 64), (2,), (648, 128, 1, 64), (648, 128, 1, 512))
    pred = replace(_pred(api, expected_family), inputs=(payload,))
    row = _row(kind, shapes, name=name)
    assert row.family == family
    assert _align((pred,), row) == {0: 0}
    assert not compare_op(pred, row, "body", _HARDWARE).fuzzy_match
    assert _align((pred,), replace(row, name=kind, kernel_type="")) == {0: 0}


def test_index_scatter_and_fused_latent_cache_store_keep_their_planes() -> None:
    api = "_C_ascend.npu_scatter_pa_kv_cache"
    key = ExpectedTensorLayout((2, 128), (2, 128), "ND", "bf16")
    scale = ExpectedTensorLayout((2, 1), (2, 1), "ND", "fp32")
    index_store = replace(_pred(api, "cache_store"), occurrence_key=(0, 0, 0, "index_store"), inputs=(key,))
    index_scale = replace(index_store, occurrence_key=(0, 0, 0, "index_scale"), inputs=(scale,))
    latent_store = replace(index_store, occurrence_key=(0, 0, 0, "kv_store"), family="kv_compress_epilog")
    scatter = _row("ScatterNdUpdateSk", ((65664, 128), (2, 1), (2, 128)))
    latent = _row("KvRmsNormRopeCache", ((2, 1, 1, 576), (512,)))
    assert _align((index_scale, index_store, latent_store), scatter, latent) == {1: 0, 2: 1}


def test_mtp_model_window_includes_complete_drafts_and_their_logits() -> None:
    draft_count = 7
    queries = _BATCH * (draft_count + 1)
    backbone_embedding = replace(_embedding(), output_shapes=f"{queries},{_HIDDEN}",
                                 input_shapes=((_VOCAB, _HIDDEN), (queries,)))
    layer = (_row("FusedInferAttentionScore"), _row("SwiGlu"))

    def head(tokens: int) -> ObservedKernelRecord:
        return _row("MatMulV3", ((tokens, _HIDDEN), (_VOCAB, _HIDDEN)), output=f"{tokens},{_VOCAB}", core="MIX")

    draft = (_embedding(), *layer, head(_BATCH), _row("ArgMaxV2", ((_BATCH, _VOCAB),)))
    gather = _row("hcom_allGather_", core="HCCL")
    rows = _timed(
        _row("_prepare_pos_seq_lens_kernel", ((_BATCH,),)), backbone_embedding, *layer, *layer,
        head(queries), gather, _row("_probabilistic_rejection_kernel"), _row("_post_update_kernel"),
        *draft * (draft_count - 1), *draft[:-1], gather, draft[-1], _row("IndexPutV2"), _row("Index"),
    )
    selection = ingest.select_steady_decode_step(_bundle(rows), expected_layers=2)
    assert selection.draft_layer_counts == (1,) * draft_count
    assert selection.row_indices == tuple(range(len(rows)))
    model_rows = ingest.model_forward_rows(rows)
    assert model_rows == rows[1:-3]
    predictions = tuple(
        replace(_pred("aclnnMatmul", "logits", "MIX"), occurrence_key=(0, 0, index, "logits"),
                matrix=ExpectedMatrixGeometry("dense_gemm", tokens, _VOCAB, _HIDDEN, tokens, "bf16", "bf16"))
        for index, tokens in enumerate((queries, *(_BATCH,) * draft_count))
    )
    pairs = _align(predictions, *model_rows)
    assert len(pairs) == len(predictions)
    assert all(model_rows[j].kernel_type == "MatMulV3" for j in pairs.values())
