# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Silicon-range regressions for dense FIA and narrow router Matmul."""

from dataclasses import replace

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_origin_step as evaluate_origin_step
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import _typed_engine, leaf_occurrence
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.affine_legalize import BitAffineLayout
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MatrixKernelSpec
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.mla.leaf import MlaPhysics
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3 = "Ascend910_9382"
_A3_9362 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_A5_PR = "Ascend950PR_9579"


def _kernel(
    model: str, sku: str, request: StepRequest, role: str, *, tp: int = 1, kv_cache_dtype: str | None = None,
) -> tuple[EvaluatedKernelReceipt, LeafExecutionProgram, ResolvedHardwareEnv]:
    case = compose_case(model, sku, options={
        "admission_mode": _PROBE,
        "quant": "w8a8", "tp": tp, "layers": 1, "kv_cache_dtype": kv_cache_dtype,
    })
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    row = next(row for row in receipt.kernels if row.occurrence_key[2:] == (0, f"s0.l0.{role}"))
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key == row.occurrence_key)
    registry = DefaultLeafFamilyRegistry()
    op = leaf_occurrence(op, registry)
    hw = plan.hardware_env
    return row, registry.lookup(op).kernel.build_program(op, hw), hw


def _op(model: str, sku: str, request: StepRequest, role: str) -> tuple[PhysicalKernelOp, ResolvedHardwareEnv]:
    case = compose_case(model, sku, options={"admission_mode": _PROBE, "quant": "w8a8", "layers": 1})
    _, _, _, plan = compile_origin_step(case, request)
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[2:] == (0, f"s0.l0.{role}"))
    return leaf_occurrence(op, DefaultLeafFamilyRegistry()), plan.hardware_env


def _measure(op: PhysicalKernelOp, leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv) -> EvaluatedKernelReceipt:
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "kernel", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    row, _ = kernel_roofline(op, hw, 0, done.time * 1000, Slot.of(leaf))
    assert 0 < row.l_star_us <= row.duration_us
    return row


def _check_hit_ledger(leaf: LeafExecutionProgram) -> None:
    service = dram_service(leaf)
    assert service.l2_hit_bytes == leaf.memory_delta.l2_hit_bytes == leaf.total_work.l2_bytes
    assert service.read_bytes == leaf.memory_delta.hbm_read_bytes
    assert service.write_bytes == leaf.memory_delta.hbm_write_bytes
    copy_hits = tuple(
        (stage, access, repeat)
        for stage, repeat in leaf.stage_runs()
        for access in stage.hbm_accesses
        if access.l2_hits_on_copy_pipe
    )
    assert service.copy_pipe_hit_bytes == sum(access.hit_bytes * repeat for _, access, repeat in copy_hits)
    for stage, access, _ in copy_hits:
        assert access.hit_bytes > 0
        assert access.copy_pipe in {"mte2_aic", "fixpipe"}
        assert any(cap.pipe == access.copy_pipe for cap in stage.caps)


@pytest.mark.parametrize(("sku", "tp", "tokens", "minimum", "maximum", "prior_kv_bytes"), (
    (_A3, 1, 2048, 500, 900, 570_425_344),
    (_A3, 2, 2048, 250, 500, 285_212_672),
    (_A2, 4, 1024, 90, 160, 37_748_736),
))
def test_arch22_fia_prefill_packs_gqa_and_keeps_the_copy_hit_ledger(
    sku: str, tp: int, tokens: int, minimum: float, maximum: float, prior_kv_bytes: int,
) -> None:
    row, leaf, hw = _kernel("qwen3-32b", sku, StepRequest("prefill", admission_mode=_PROBE, tokens=tokens, scope="model"), "attn", tp=tp)
    assert minimum <= row.duration_us <= maximum
    assert 0 < row.l_star_us <= row.duration_us
    runs = tuple(leaf.stage_runs())
    assert any(stage.stage_id == "s2_pipeline" for stage, _ in runs)
    kv_runs = tuple(
        (access, count) for stage, count in runs
        if stage.stage_id.startswith("kv_payload_and_scales") or stage.stage_id == "s2_pipeline"
        for access in stage.hbm_accesses
        if access.copy_pipe == "mte2_aic" and access.dram_service_bytes > 0
    )
    assert 0 < sum(access.aligned_bytes * count for access, count in kv_runs) < prior_kv_bytes
    compulsory_kv_bytes = tokens * (8 // tp) * 2 * 128 * 2
    assert sum(access.dram_service_bytes * count for access, count in kv_runs) == compulsory_kv_bytes
    assert all(access.l2_hits_on_copy_pipe and access.hit_bytes > 0 for access, _ in kv_runs)
    for stage, _ in runs:
        if stage.stage_id.startswith("kv_payload_and_scales") or stage.stage_id == "s2_pipeline":
            owners = next(len(term.units) for term in stage.placement if term.pipe == "mte2_aic")
            cap = next(cap for cap in stage.caps if cap.pipe == "mte2_aic")
            per_owner = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core").value
            assert cap.max_rate * 1000 == pytest.approx(per_owner * owners)
    service = dram_service(leaf)
    assert 0 < service.copy_pipe_hit_bytes < service.l2_hit_bytes
    _check_hit_ledger(leaf)


@pytest.mark.parametrize("sku", (_A2, _A3))
def test_arch22_prefill_packs_mha_and_mqa(sku: str) -> None:
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=2048, scope="model")
    op, hw = _op("qwen3-32b", sku, request, "attn")
    kernel = DefaultLeafFamilyRegistry().lookup(op).kernel
    assert isinstance(op.spec, AttentionKernelSpec)
    timings = []
    for heads in (op.spec.num_kv_heads, op.spec.num_q_heads, 1):
        variant = replace(op, spec=replace(op.spec, num_kv_heads=heads))
        leaf = kernel.build_program(variant, hw)
        assert any(stage.stage_id == "s2_pipeline" for stage, _ in leaf.stage_runs())
        _check_hit_ledger(leaf)
        timings.append(_measure(variant, leaf, hw).duration_us)
    assert max(timings) <= 1.2 * min(timings)


@pytest.mark.parametrize("kv_dtype", (DTypeCode.INT8, DTypeCode.FP8_E4M3))
def test_arch22_tnd_prefill_excludes_quantized_kv(kv_dtype: DTypeCode) -> None:
    op, hw = _op("qwen3-32b", _A3, StepRequest("prefill", admission_mode=_PROBE, tokens=512, scope="model"), "attn")
    assert isinstance(op.spec, AttentionKernelSpec) and op.spec.kv_layout == "TND"
    variant = replace(op, spec=replace(op.spec, kv_dtype=kv_dtype))
    leaf = DefaultLeafFamilyRegistry().lookup(op).kernel.build_program(variant, hw)
    assert all(stage.stage_id != "s2_pipeline" for stage, _ in leaf.stage_runs())
    assert dram_service(leaf).copy_pipe_hit_bytes == 0
    _check_hit_ledger(leaf)


def test_arch22_prefill_keeps_uncapped_hits_on_l2() -> None:
    op, hw = _op("qwen3-32b", _A3, StepRequest("prefill", admission_mode=_PROBE, tokens=512, scope="model"), "attn")
    band_entries = tuple(
        entry for entry in hw.primitive_binding.band_entries
        if "mte2_aic_hit_bytes_per_s_per_core" not in entry.band.value
    )
    hw = replace(hw, primitive_binding=replace(hw.primitive_binding, band_entries=band_entries))
    assert not hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core").found
    leaf = DefaultLeafFamilyRegistry().lookup(op).kernel.build_program(op, hw)
    hits = [access for stage, _ in leaf.stage_runs() for access in stage.hbm_accesses if access.hit_bytes]
    assert any(access.copy_pipe == "mte2_aic" for access in hits)
    assert all(not access.l2_hits_on_copy_pipe for access in hits if access.copy_pipe != "fixpipe")
    _check_hit_ledger(leaf)


@pytest.mark.parametrize(("model", "sku", "cache", "role", "phase", "implementation"), (
    ("qwen3-32b", _A3, "c8", "attn", "decode", "fused_infer_attention_score"),
    ("qwen3-32b", _A5, "mxfp8", "attn", "prefill", "qfa_mxfp8_tnd"),
))
def test_attention_variants_conserve_the_l2_hit_ledger(
    model: str, sku: str, cache: str | None, role: str, phase: str, implementation: str,
) -> None:
    request = (StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=256, scope="model") if phase == "decode"
               else StepRequest("prefill", admission_mode=_PROBE, tokens=512, scope="model"))
    _, leaf, _ = _kernel(model, sku, request, role, kv_cache_dtype=cache)
    assert leaf.implementation_id == implementation
    assert leaf.memory_delta.l2_hit_bytes > 0
    _check_hit_ledger(leaf)


def test_mla_decode_conserves_the_l2_hit_ledger() -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=256, scope="model")
    op, hw = _op("deepseek-v3.2", _A5, request, "attn")
    assert isinstance(op.spec, AttentionKernelSpec)
    mla_op = replace(
        op,
        spec=replace(op.spec, variant="mla_decode"),
        abi_binding=replace(op.abi_binding, implementation_id="mla_decode", aclnn_symbol="aclnnFusedInferAttentionScore"),
    )
    leaf = MlaPhysics().build_program(mla_op, hw)
    assert leaf.implementation_id == "mla_decode"
    assert leaf.memory_delta.l2_hit_bytes > 0
    _check_hit_ledger(leaf)


def test_a5_fia_prefill_issues_causal_tiles_and_writes_all_query_heads() -> None:
    row, leaf, _ = _kernel("qwen3-32b", _A5, StepRequest("prefill", admission_mode=_PROBE, tokens=512, scope="model"), "attn")
    # Four causal query tiles of 128 rows see 1, 2, 3 and 4 KV tiles.
    # Both QK and PV execute one FMA per score element and head channel.
    tiled_pairs = 128 * 128 * sum(range(1, 5))
    assert leaf.total_work.total_aic_flops == 4 * 64 * 128 * tiled_pairs
    assert row.hbm_write_bytes == 512 * 64 * 128 * 2
    assert 0 < row.l_star_us <= row.duration_us
    assert row.bound_type == "aic"
    assert dram_service(leaf).copy_pipe_hit_bytes == 0


def test_single_kv_head_uses_effective_pitch_and_one_owner() -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, scope="model")
    op, hw = _op("qwen3-32b", _A5, request, "attn")
    assert isinstance(op.spec, AttentionKernelSpec)
    geometry = replace(op.spec, num_q_heads=1, num_kv_heads=1, kv_layout="PA_BSND")
    core = replace(op, spec=geometry, stream_overlap=Slot.of(StreamOverlapContract(
        op.stream_id, "compute_main", aic_core_partition=(0,), aiv_core_partition=(0, 1),
    )))
    registry = DefaultLeafFamilyRegistry()
    leaf = registry.lookup(core).kernel
    arch = hw.microarch.value
    # An active AIC can use more than the nominal 1/N share of the HBM bus.
    # The independent one-owner P01 measurement is also bounded by the die.
    dense_rate = min(
        hw.cold_aic_hbm_bw(1).value, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value,
    ) / 1000
    assert dense_rate < arch.hbm_read_gbps * 1e6
    packed = leaf.build_program(core, hw)
    packed_caps = [cap.max_rate for stage, _ in packed.stage_runs() for cap in stage.caps if cap.pipe == "hbm_r"]
    assert any(cap == pytest.approx(dense_rate) for cap in packed_caps)

    layouts = tuple(replace(layout, affine_view=Slot.of(
        BitAffineLayout("kv_backing", 8192 * 1024, 128, 0, (1024, 128), (8192, 16), 16, DTypeCode.BF16),
    )) if port.port_name in {"key", "value", "key_cache", "value_cache", "kv_cache", "kv"} else layout
                    for port, layout in zip(core.input_ports, core.inputs, strict=True))
    assert layouts != core.inputs
    strided = leaf.build_program(replace(core, inputs=layouts), hw)
    strided_caps = [cap.max_rate for stage, _ in strided.stage_runs() for cap in stage.caps if cap.pipe == "hbm_r"]
    measured = next(pt.bps_p50 for pt in hw.primitive_binding.strided_cold_surface
                    if pt.l2_cached and (pt.row_bytes, pt.stride_bytes) == (256, 1024))
    assert strided_caps and min(strided_caps) == pytest.approx(min(dense_rate, measured / 1000))


def _decode_service(
    row: EvaluatedKernelReceipt, leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv, *, tp: int, ctx: int,
) -> None:
    """Check tiled BF16 GQA against the measured port rates and physical capacities."""
    arch = hw.microarch.value
    stages = {s.stage_id: s for s in leaf.stages}
    stream = stages["s2_decode_stream"]
    owners = next(len(p.units) for p in stream.placement if p.pipe == "aic")
    hbm = next(c.max_rate for c in stream.caps if c.pipe == "hbm_r")
    # Each request appends one token. The PA_BSND row pitch is Hkv * D * bytes.
    row_bytes = 128 * 2
    pitch = (8 // tp) * row_bytes
    points = {p.stride_bytes: p.bps_p50 for p in hw.primitive_binding.strided_cold_surface
              if p.l2_cached and p.row_bytes == row_bytes}
    # 2048 is the log2 midpoint of the two sealed strides.
    strided = (points[1024] + points[4096]) / 2 if pitch == 2048 else points[pitch]
    assert hbm == pytest.approx(min(
        hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value,
        hw.cold_aic_hbm_bw(owners).value, strided,
    ) / 1000)
    kv = 4 * (ctx + 1) * (8 // tp) * 2 * row_bytes
    assert stream.work.hbm_read_bytes == kv
    assert leaf.useful_flops.value == (("bf16", 4 * (ctx + 1) * (64 // tp) * 2 * (128 + 128)),)
    qk = 4 * (8 // tp) * 16 * (((ctx + 1 + 15) // 16) * 16)
    assert stream.work.total_aic_flops == qk * 2 * (128 + 128)
    # The controller overlaps the KV service but can only start after the
    # descriptor batch. This supplies a lower bound without measured model times.
    batch = stages["fia_batch_schedule"].latency_ms
    cv = stages["fia_cv_schedule"].latency_ms
    assert (batch + max(cv, kv / hbm)) * 1000 <= row.duration_us
    assert 0 < row.l_star_us <= row.duration_us
    # Compare the independent control and KV transfer cuts. An extra PA
    # page can change which resource dominates even for short sequences.
    assert row.bound_type == ("hbm" if kv / hbm > batch + cv else "aiv")
    # Execute every stage serially, allowing no overlap between its pipes.
    # The resulting work sum is a finite physical ceiling for these single-kernel cases.
    serial_ms = 0.0
    for stage in stages.values():
        work = stage.work
        serial_ms += stage.latency_ms
        serial_ms += work.total_aic_flops * arch.aic_count / (hw.native_cube_peak_tflops("bf16") * 1e9 * owners)
        serial_ms += work.vector_time_us(dict(hw.vector_peaks_tflops)) * arch.aiv_count / (2 * owners * 1000)
        serial_ms += work.hbm_read_bytes / hbm + work.hbm_write_bytes / (arch.hbm_write_gbps * 1e6)
        hits = sum(a.hit_bytes for a in stage.hbm_accesses if not a.l2_hits_on_copy_pipe)
        serial_ms += hits * 1000 / arch.chip_pipe_rate("l2")
        for pipe, units, amount in (
            ("mte1", owners, work.mte1_bytes), ("fixpipe", owners, work.fixpipe_bytes),
            ("mte2_aic", owners, work.mte2_aic_bytes), ("mte2_aiv", 2 * owners, work.mte2_aiv_bytes),
            ("mte3", 2 * owners, work.mte3_bytes),
        ):
            rate = arch.chip_pipe_rate(pipe, active_units=Slot.of(units)) / 1000
            caps = [c.max_rate for c in stage.caps if c.pipe == pipe]
            copied = sum(a.aligned_bytes for a in stage.hbm_accesses if a.copy_pipe == pipe)
            serial_ms += max(amount, copied) / min([rate, *caps])
    assert row.duration_us <= serial_ms * 1000



@pytest.mark.parametrize("sku", (_A5, _A3, _A3_9362, _A2))
def test_short_fia_decode_is_aiv_bound_with_a_small_compulsory_cut(sku: str) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=256, scope="model")
    row, leaf, hw = _kernel("qwen3-32b", sku, request, "attn", tp=2)
    _decode_service(row, leaf, hw, tp=2, ctx=256)
    assert row.bound_type == "aiv"
    assert 0 < row.l_star_us <= 3.0
    stages = {stage.stage_id: stage for stage, _ in leaf.stage_runs()}
    for name in ("fia_batch_schedule", "fia_cv_schedule"):
        stage = stages[name]
        assert stage.latency_ms > 0
        assert stage.placement[0].pipe == "aiv"
        assert not stage.hbm_accesses
    assert any(edge.src_stage == "fia_cv_schedule" and edge.dst_stage == "normalize" for edge in leaf.sync_edges)


@pytest.mark.parametrize("ctx", (256, 512, 1024))
@pytest.mark.parametrize("sku", (_A5, _A3))
def test_short_fia_decode_obeys_the_tp1_control_and_page_cuts(ctx: int, sku: str) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=ctx, scope="model")
    row, leaf, hw = _kernel("qwen3-32b", sku, request, "attn")
    _decode_service(row, leaf, hw, tp=1, ctx=ctx)


@pytest.mark.parametrize(("sku", "tp", "contexts"), (
    (_A3, 1, (4096, 8192, 32768)),
    (_A5, 4, (8192, 16255, 16256, 16384, 32768)),
    (_A5_PR, 1, (32768,)),
))
def test_long_fia_decode_streams_near_the_hbm_floor(sku: str, tp: int, contexts: tuple[int, ...]) -> None:
    previous = 0.0
    for ctx in contexts:
        request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=ctx, scope="model")
        row, leaf, hw = _kernel("qwen3-32b", sku, request, "attn", tp=tp)
        assert row.hbm_read_bytes >= 4 * ctx * (8 // tp) * 2 * 128 * 2
        assert row.bound_type == "hbm"
        _decode_service(row, leaf, hw, tp=tp, ctx=ctx)
        assert row.duration_us > previous
        previous = row.duration_us
        _check_hit_ledger(leaf)
        stages = {stage.stage_id: stage for stage, _ in leaf.stage_runs()}
        cv = stages["fia_cv_schedule"]
        stream = stages["s2_decode_stream"]
        assert cv.latency_ms * 1000 < row.l_star_us
        assert stream.work.total_aic_flops > 0 and stream.work.total_aiv_ops > 0
        assert not any(edge.src_stage == cv.stage_id and edge.dst_stage == stream.stage_id for edge in leaf.sync_edges)
        if sku == _A5 and ctx == 32768:
            assert 2 * 4 * (8 // tp) * ctx * 2 * 128 * 2 >= hw.microarch.value.l2_bytes
        if sku == _A5 and ctx == 8192:
            assert 2 * 4 * (8 // tp) * ctx * 2 * 128 * 2 < hw.microarch.value.l2_bytes


@pytest.mark.parametrize(("sku", "minimum", "maximum"), (
    (_A5, 3.2, 4.8), (_A3, 8.5, 13.0), (_A3_9362, 8.5, 13.0), (_A2, 8.5, 13.0),
))
def test_narrow_router_decode_exposes_fixpipe_at_low_occupancy(sku: str, minimum: float, maximum: float) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=256, scope="model")
    row, leaf, hw = _kernel("qwen3-30b-a3b", sku, request, "router")
    assert row.aclnn_symbol == ("aclnnMm" if sku in {_A3, _A3_9362} else "aclnnMatmul")
    assert minimum <= row.duration_us <= maximum
    assert row.bound_type == "aic"
    assert 0 < row.l_star_us <= 1.0
    setup = next(stage for stage, _ in leaf.stage_runs() if stage.stage_id == "fixpipe_setup")
    assert setup.placement[0].pipe == "fixpipe"
    assert 1 <= len(setup.placement[0].units) <= 4
    assert setup.latency_ms * 1e6 > hw.primitive_band("P03_fixpipe", "setup_ns").value


@pytest.mark.parametrize("tokens", (256, 512))
def test_a5_narrow_router_prefill_drains_through_fixpipe(tokens: int) -> None:
    row, leaf, _ = _kernel("qwen3-30b-a3b", _A5, StepRequest("prefill", admission_mode=_PROBE, tokens=tokens, scope="model"), "router")
    assert 7.5 <= row.duration_us <= 10.5
    assert row.bound_type == "aic"
    assert 0 < row.l_star_us <= row.duration_us
    store = next(stage for stage, _ in leaf.stage_runs() if stage.stage_id == "store")
    assert store.placement[0].pipe == "fixpipe"
    assert 1 < len(store.placement[0].units) <= 4


@pytest.mark.parametrize("sku", (_A2, _A3, _A5))
def test_router_matmul_keeps_critical_owner_service_across_width_and_wave_boundaries(sku: str) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=256, scope="model")
    op, hw = _op("qwen3-30b-a3b", sku, request, "router")
    assert isinstance(op.spec, MatrixKernelSpec)
    kernel = DefaultLeafFamilyRegistry().lookup(op).kernel
    rows = sorted({1, 8192, *(m + tail for m in range(16, 8192, 16) for tail in (-1, 0, 1)
                              if m <= 256 or m % 128 == 0)})
    for shapes in ([(4, n) for n in (127, 128, 129, 160, 256)], [(m, 128) for m in rows]):
        for m, n in shapes:
            spec = replace(op.spec, m=m, padded_m=0, n=n, k=2048)
            variant = replace(op, spec=spec, input_ports=(), output_ports=())
            leaf = kernel.build_program(variant, hw)
            row = _measure(variant, leaf, hw)
            # A wider problem can recruit an additional core, so latency
            # need not increase. The 16x16 issued tile count is invariant.
            mt, nt = (m + 15) // 16, (n + 15) // 16
            assert leaf.total_work.total_aic_flops == 2 * mt * 16 * nt * 16 * 2048, (sku, m, n)
            if m == 4:
                assert row.bound_type == "aic"
                load = next(stage for stage, _ in leaf.stage_runs() if stage.stage_id == "matmul_strip")
                owners = next(term.units for term in load.placement if term.pipe == "aic")
                assert 0 < len(set(owners)) == len(owners) <= nt
                assert load.work.mte1_bytes > 0 and any(cap.pipe == "mte1" for cap in load.caps)
