# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine and production-receipt regression coverage for rotary and paged KV writes."""

from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import _calibrated_stars_spec, _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import RotaryParams, VectorNormKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.rotary.common import (
    PRECOMPUTE_ABI,
    ROTARY_LEAF_ABIS,
    SISO_ABI,
)
from mindie_agent.sim.prediction.runtime.host_submission import StarsDescriptorQueue, StarsSpec
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case as compose_origin_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_SPLIT_MROPE = "split_qkv_rmsnorm_mrope_kernel"


def _qwen_cache(sku, request):
    case = compose_case("qwen3-32b", sku, admission_mode=_PROBE, tp=2, layers=1, quant="w8a8",
                        prompt_tokens=2048, output_tokens=2)
    spine = CanonicalOriginSpine(parse_case(case))
    env = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    cache = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "cache_store")
    assert cache.abi_binding.launch_path == "torch_npu"
    leaf = spine.lower_kernel(cache, env.hardware).source
    receipt = next(row for row in spine.evaluate(plan).kernels if row.occurrence_key == cache.occurrence_key)
    assert receipt.l_star_us <= receipt.duration_us
    return cache, leaf, receipt, env.hardware


@pytest.mark.tier0
@pytest.mark.parametrize("sku", [_A5, _A3])
def test_cache_store_decode_scales_with_aiv_owners(sku):
    # TemplateNormal and DoNoCompressOpTiling split a contiguous block
    # across each owner. At 65 rows both devices need a short final block.
    for batch in (1, 4, 16, 65):
        cache, leaf, receipt, hw = _qwen_cache(sku, StepRequest("decode", admission_mode=_PROBE, context=1024, sequences=batch, scope="model"))
        assert cache.spec.tokens == batch
        read, store = leaf.stages
        arch = hw.microarch.value
        block = ceil(batch / arch.aiv_count)
        cores = tuple(range(ceil(batch / block)))
        assert read.placement[0].pipe == "mte2_aiv"
        assert store.placement[0].pipe == "mte3"
        assert read.placement[0].units == store.placement[0].units == cores
        scatter = hw.gather_cold_bw(cache.spec.row_bytes / 2, scatter=True).value
        assert next(cap.max_rate for cap in store.caps if cap.pipe == "hbm_w") == pytest.approx(
            scatter * len(cores) / (hw.microarch.value.aiv_count * 1000),
        )
        copy_rate = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value
        assert next(cap.max_rate for cap in store.caps if cap.pipe == "mte3") == pytest.approx(copy_rate * len(cores) / 1000)
        ports = {p.port_name: p for p in cache.input_ports}
        assert ports["slot_mapping"].physical_bytes == batch * 4
        assert ports["key"].physical_bytes == ports["value"].physical_bytes == batch * 4 * 128 * 2
        data = ports["key"].physical_bytes + ports["value"].physical_bytes
        assert sum(a.logical_bytes for a in store.hbm_accesses) == data == receipt.hbm_write_bytes
        # Arch35 CopyInSlotMap runs for each queue, Arch22 reads once
        # before copying both payloads. Both touch the same backing slots.
        mapping = [a for a in read.hbm_accesses if a.operand_port.value.value == "slot_mapping"]
        assert [a.logical_bytes for a in mapping] == [batch * 4] * (2 if sku == _A5 else 1)
        assert sum(a.logical_bytes for a in read.hbm_accesses) == data + len(mapping) * batch * 4
        burst = arch.hbm_burst_granule_bytes
        assert receipt.hbm_read_bytes == data + ceil(batch * 4 / burst) * burst


@pytest.mark.tier0
def test_cache_store_prefill_keeps_paged_writes_within_budget():
    cache, leaf, receipt, hw = _qwen_cache(_A3, StepRequest("prefill", admission_mode=_PROBE, tokens=2048, scope="model"))
    assert cache.spec.tokens == 2048
    owners = ceil(2048 / ceil(2048 / hw.microarch.value.aiv_count))
    assert len(leaf.stages[-1].placement[0].units) == owners
    assert 4.0 <= receipt.duration_us <= 12.0

    # The canonical CANN ABI uses the same scatter physics under a stream mask.
    symbol = cann_symbols.ScatterPaKvCache
    native = replace(cache, family="sparse_indexer", abi_binding=replace(
        cache.abi_binding, implementation_id=symbol, aclnn_symbol=symbol, launch_path="aclnn",
    ), stream_overlap=Slot.of(StreamOverlapContract(cache.stream_id, "compute_main", aiv_core_partition=(3, 7))))
    descriptor = DefaultLeafFamilyRegistry().lookup(native)
    masked = descriptor.kernel.build_program(native, hw)
    assert all(stage.placement[0].units == (3, 7) for stage in masked.stages)
    assert tuple(a.operand_port.value.value for a in masked.stages[0].hbm_accesses) == ("key", "value", "slot_mapping")
    store_cap = next(cap for cap in masked.stages[-1].caps if cap.pipe == "mte3")
    store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value
    assert store_cap.rate_scope == "chip_total"
    assert store_cap.max_rate == pytest.approx(store * 2 / 1000)
    engine = _typed_engine(hw, (native,))
    done = lower_leaf_program(masked, hw).start(engine, "cache", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time is not None
    assert done.time >= masked.total_work.mte3_bytes / store_cap.max_rate


def _triton_rotary(sku, symbol, tokens=4):
    head_dim, q_heads = 128, 32
    rotary = Slot.of(RotaryParams(head_dim, head_dim, q_heads, head_dim))
    if symbol == PRECOMPUTE_ABI:
        spec = VectorNormKernelSpec(rows=tokens, width=head_dim, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32)
    else:
        assert symbol == SISO_ABI
        spec = VectorNormKernelSpec(variant="rotary_embedding", rows=tokens * q_heads, width=head_dim,
                                    rotary=rotary)
    op = PhysicalKernelOp(
        (0, 0, 0, symbol), (symbol,), "rotary",
        ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "triton", "caller", EMPTY_SLOT),
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )
    hw = resolve_hardware_env(sku)
    lower = CanonicalOriginSpine(parse_case(compose_case("qwen3-32b", sku, admission_mode=_PROBE)))
    program = lower.lower_kernel(op, hw)
    engine = _typed_engine(hw, (op,))
    done = program.start(engine, symbol, engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time is not None

    # Full Engine + StarsDescriptorQueue replay includes hardware launch pacing.
    queued_engine = _typed_engine(hw, (op,))
    stars_spec = _calibrated_stars_spec(
        StarsSpec("die", 64, 1, 0.0, 0.0, "stream_predecessor_done", "P15"),
        hw.dispatch_envelope.value,
    )
    queue = StarsDescriptorQueue(stars_spec, die_id=0, controller_id="die0")
    queue.ensure_engine_resources(queued_engine)
    completed = queued_engine.future(f"{symbol}:completed")
    _, issued = queue.submit_ready(
        queued_engine, symbol, queued_engine.submit("host_ready"), completed,
        interval_ms=0.0, first_ms=0.0, declared_pacing=True,
    )
    queued_done = program.start(queued_engine, symbol, issued)
    queued_engine.on_complete(queued_done, lambda _ev: queued_engine.resolve(completed), native_hook=True)
    queued_engine.advance(until=(queued_done,))
    assert queued_done.time is not None
    return program.source, done.time * 1000, queued_done.time * 1000, hw


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "symbol"), [(_A5, PRECOMPUTE_ABI), (_A5, SISO_ABI)])
def test_triton_rotary_decode_keeps_service_above_launch(sku, symbol):
    leaf, duration_us, queued_us, hw = _triton_rotary(sku, symbol)
    vector_floor_us = dict(hw.microarch.value.invocation_floors_ms)["vector"] * 1000
    expected_setup_ms = (
        hw.primitive_band("P11_simt", "simt_launch_ns").value / 1e6 if symbol == PRECOMPUTE_ABI else 0.0
    )
    assert leaf.floor.provenance == "hardware_invocation"
    assert leaf.floor.dispatch_floor_ms == 0.0
    assert leaf.floor.setup_ms == pytest.approx(expected_setup_ms)
    assert duration_us >= vector_floor_us
    assert queued_us >= 1.0
    assert queued_us == pytest.approx(duration_us + hw.dispatch_envelope.value.aiv_first_issue_ms * 1000)
    assert leaf.lineage.theoretical_bound.l_star_us <= duration_us
    assert {core for stage in leaf.stages for place in stage.placement for core in place.units} == set(range(4))
    assert leaf.total_work.hbm_read_bytes > 0
    assert leaf.total_work.hbm_write_bytes > 0
    assert leaf.total_work.total_aiv_ops > 0
    if symbol == PRECOMPUTE_ABI:
        assert leaf.total_work.total_aiv_ops == 4 * 128
        stage = next(stage for stage in leaf.stages if stage.stage_id == "rotate_0")
        simt_rate = hw.primitive_band("P11_simt", "simt_warp_instructions_per_s_per_aiv").value
        # Four warps compute the FP32 coefficients, with one issue for the row.
        simt_ms = 5 * 1000 / simt_rate
        assert stage.work.vector_time_us(dict(hw.vector_peaks_tflops)) / 1000 < simt_ms
        equivalent_ops = stage.work.vector_time_us(dict(hw.vector_peaks_tflops)) * dict(hw.vector_peaks_tflops)["vector"] * 1e6
        assert equivalent_ops / stage.caps[0].max_rate == pytest.approx(simt_ms)
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0)
        assert stage.latency_ms == pytest.approx(flag_ns / 1e6 + 12 * 1000 / hw.microarch.value.nominal_clock_hz)


@pytest.fixture(scope="module")
def fused_rotary():
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, sequences=8, scope="model")
    case = compose_origin_case("qwen3-32b", _A3, options={"admission_mode": _PROBE, "quant": "w8a8", "tp": 2, "layers": 1})
    spine, env, _, plan = compile_origin_step(case, request)
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.abi_binding.implementation_id == _SPLIT_MROPE)
    assert _SPLIT_MROPE not in ROTARY_LEAF_ABIS
    return spine, env.hardware, op


@pytest.mark.tier0
def test_fused_rotary_keeps_qkv_traffic_and_head_work_with_partition(fused_rotary):
    spine, hw, op = fused_rotary
    full = spine.lower_kernel(op, hw).source
    assert full.family == "vector"
    partition = (2, 5)
    masked = replace(op, stream_overlap=Slot.of(StreamOverlapContract(op.stream_id, "compute_main",
                                                                     aiv_core_partition=partition)))
    limited = spine.lower_kernel(masked, hw).source
    assert limited.total_work.hbm_write_bytes == full.total_work.hbm_write_bytes
    assert limited.total_work.total_aiv_ops == full.total_work.total_aiv_ops
    assert next(stage.latency_ms for stage in limited.stages if stage.stage_id == "tile_control") > next(
        stage.latency_ms for stage in full.stages if stage.stage_id == "tile_control"
    )


@pytest.mark.tier0
def test_fused_rotary_empty_query_ignores_padded_spec_rows(fused_rotary):
    spine, hw, op = fused_rotary
    query = next(port for port in op.output_ports if port.port_name == "query")
    empty = replace(query, logical_shape=(0, *query.logical_shape[1:]), payload_bytes=0)
    leaf = spine.lower_kernel(replace(op, output_ports=(empty,)), hw).source
    assert leaf.stages == ()
    assert leaf.total_work.total_aiv_ops == leaf.total_work.total_hbm_bytes == 0


@pytest.mark.tier0
@pytest.mark.parametrize("head_dim", (64, 96))
def test_fused_rotary_flattened_and_portless_heads_keep_qkv_work(fused_rotary, head_dim):
    spine, hw, op = fused_rotary
    rows, q_heads, kv_heads = 8, 4, 2
    spec = VectorNormKernelSpec(rows=rows, width=(q_heads + 2 * kv_heads) * head_dim,
                                num_heads=q_heads, head_dim=head_dim)

    def port(name, heads):
        shape = (rows, heads * head_dim)
        size = rows * heads * head_dim * 2
        return TensorPortContract(name, "ND", DTypeCode.BF16, shape, shape, size, size)

    v = port("value", kv_heads)
    explicit = (v, port("query", q_heads), port("key", kv_heads))
    base = replace(op, spec=spec, inputs=(), outputs=(), input_ports=())
    for outputs in (explicit, (v,), ()):
        leaf = spine.lower_kernel(replace(base, output_ports=outputs), hw).source
        # Each Q/K head contributes one reciprocal-square-root operation.
        sfu = next(stage for stage in leaf.stages if stage.stage_id == "sfu")
        assert sfu.work.total_aiv_ops == rows * (q_heads + kv_heads)
        assert leaf.total_work.hbm_write_bytes == rows * (q_heads + 2 * kv_heads) * head_dim * 2
