# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped-matrix bounds, routing occupancy, and capture-local checkpoint geometry."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import _bus_times, dram_service, kernel_roofline, step_roofline
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingRealizationContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
from mindie_agent.sim.ir.origin_receipt import StepSummaryMetrics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.observations.captures import (
    CaptureCaseMetadata,
    _observed_local_experts,
    read_capture_profile,
)
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    GroupedMoeKernel,
    _groups,
    zipf_active_experts,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.reconciliation.ruler import evaluate_capture_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _write_capture(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Start Time(us)", "Duration(us)", "Input Shapes", "Input Data Types"))
        writer.writerows(rows)


_GROUPED_NZ = (
    "aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul", "GroupedMatmul", 10, 190,
    "1952,2048;64,128,128,16,32;;64,32,4096,2;;;;64;1952,32,2",
    "DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;DT_FLOAT8_E8M0;FLOAT;FLOAT16;FLOAT16;INT64;DT_FLOAT8_E8M0",
)


@pytest.mark.parametrize(("observed", "expected"), ((64, 64), (2, 288)))
def test_pruned_glm_capture_drives_composition(tmp_path, observed, expected):
    path = tmp_path / "kernel_details_rank0.csv"
    weight_row = (*_GROUPED_NZ[:4], _GROUPED_NZ[4].replace("64", str(observed)), _GROUPED_NZ[5])
    _write_capture(path, (
        ("_prepare_prefill_inputs_kernel", "prepare", 0, 1, "1", ""),
        ("_prepare_pos_seq_lens_kernel", "prepare", 2, 1, "1", ""),
        weight_row,
    ))
    path.with_name("capture_meta.json").write_text(
        json.dumps({"profiled_phase": "prefill", "prefill_context_tokens": 0}), encoding="utf-8",
    )
    metadata = CaptureCaseMetadata(
        "glm-prefill", path, rank=0, model_key="glm-5.3-flash", num_layers=4, quant="mxfp8",
        kv_cache_dtype="fp8", tp=1, ep=1, prompt_tokens=244, output_tokens=1,
        execution_slice="aclgraph_piecewise", hardware="Ascend950DT_9582",
    )
    assert load_model("glm-5.3-flash").num_experts == 288
    assert observed == 64 or observed < load_model("glm-5.3-flash").top_k
    assert read_capture_profile(metadata, path).observed_local_experts == observed

    class Prediction:
        compose_case = staticmethod(compose_case)
        evaluation = None

        def evaluate_step(self, case, request):
            assert case.model.num_experts == expected
            assert request.phase == "prefill"
            self.evaluation = evaluate_step(case, request)
            return self.evaluation

    prediction = Prediction()
    result = evaluate_capture_case(metadata, prediction_api=prediction)
    assert result.report is not None, result.reason
    assert prediction.evaluation is not None
    receipt = next(k for k in prediction.evaluation.evaluated_origin.kernels
                   if k.family == "grouped_gemm" and k.occurrence_key[-1].endswith("expert_down"))
    assert 0 < receipt.l_star_us < 150.0
    assert receipt.l_star_us <= receipt.duration_us


@pytest.mark.parametrize(("group_shapes", "dtype", "expected"), (
    ("16,2048;32,2048,1536;;;;;;32", "", 32),
    ("16,2048;32,2048,1536;;;;;;31", "", None),
    ("16,2048;32,2048,1536;;;;;;32", "BF16;BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT", None),
    ("16,2048;32,2048,1536;;;;;;32", ";BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT", None),
    ("16,2048;32,2048,1536;;;;;;32", " ; ; ", 32),
    ("16,2048;1,2048,1536;;;;;;1", "", None),
    ("16,2048;2048,1536;;;;;;32", "", None),
))
def test_capture_expert_extent_requires_group_list(tmp_path, group_shapes, dtype, expected):
    path = tmp_path / "kernel_details_rank0.csv"
    _write_capture(path, (("aclnnGroupedMatmulV5", "GroupedMatmul", 1, 15, group_shapes, dtype),))
    assert read_capture_profile(CaptureCaseMetadata("capture"), path).observed_local_experts == expected


def test_capture_v1_swiglu_weights_use_second_input():
    path = Path(__file__).parents[2] / "profiler/fixtures/trace_structure/speculative/kernel_details.csv"
    assert _observed_local_experts(path) == 256


@pytest.mark.parametrize(("name", "kind"), (
    ("aclnnGroupedMatmulSwigluQuantWeightNzV2", "GroupedMatmulSwigluQuant"),
    ("GroupedMatmulSwigluQuant", "GroupedMatmulSwigluQuantV2"),
))
def test_capture_v2_weights_ignore_single_group_wrapper(tmp_path, name, kind):
    path = tmp_path / "kernel_details_rank0.csv"
    _write_capture(path, (
        ("GroupedMatmul", "GroupedMatmul", 1, 9, "16,2048;1,2048,1536;1", ""),
        (name, kind, 10, 15, "16,2048;64,2048,1536;;32,2048,1536;32", ";BF16;;BF16;DT_INT64"),
    ))
    assert _observed_local_experts(path) == 32
    assert _observed_local_experts(path, (1_000, 10_000)) is None


def test_capture_interval_requires_start_column(tmp_path):
    path = tmp_path / "kernel_details_rank0.csv"
    path.write_text('Name,Input Shapes\nGroupedMatmul,"16,2048;32,2048,1536;32"\n', encoding="utf-8")
    assert _observed_local_experts(path) == 32
    assert _observed_local_experts(path, (0, 20_000)) is None


def _grouped_op(spec, family="grouped_gemm", symbol=symbols.GroupedMatmul, *, implementation=None):
    binding = ResolvedAbiCapability(
        implementation or family, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    return PhysicalKernelOp(
        (0, 0, 0, "grouped"), ("grouped",), family, binding, (), (), spec,
        0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _single_kernel_step(op, hw, leaf, duration_us):
    receipt, work = kernel_roofline(op, hw, 0, duration_us, Slot.of(leaf))
    summary = StepSummaryMetrics(duration_us, 0, 0, 0, 0, 0, 1, Metric.unobserved(), Metric.unobserved(), 0, 0)
    step = step_roofline(summary, (receipt,), hw, scalar_ranks=frozenset(), resource_cut_us=0,
                         critical_path_us=receipt.l_star_us, kernel_work=Slot.of((work,)))
    assert step.l_star_step_us == pytest.approx(receipt.l_star_us, abs=1e-6)
    assert step.l_star_resource_cut_us <= receipt.l_star_us + 1e-6
    return receipt, work


def test_grouped_quant_matmul_step_uses_compulsory_traffic_and_guards_zero_floor():
    hw = resolve_hardware_env("Ascend910_9382")
    spec = MatrixKernelSpec(
        variant="grouped_gemm", m=128, n=4096, k=4096, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
        compute_dtype=DTypeCode.INT8, transpose_b=True, grouped=Slot.of(GroupedMatrixParams(group_rows=(64, 64))),
    )
    op = _grouped_op(spec, "mx_quant_matrix", symbols.QuantMatmulV4, implementation=symbols.QuantMatmulV4)
    leaf = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    scheduled = dram_service(leaf)
    receipt, work = _single_kernel_step(op, hw, leaf, 100)
    floor = leaf.lineage.theoretical_bound.hbm_floor_us
    assert receipt.capture_lineage.value.theoretical_bound.hbm_floor_us == floor
    assert _bus_times(hw, work.dram, scalar=False, physical=True)[2] == pytest.approx(floor, abs=1e-6)
    assert work.dram.read_bytes < receipt.hbm_read_bytes == scheduled.read_bytes
    assert work.dram.l2_hit_bytes == 0

    invalid = replace(leaf, lineage=replace(leaf.lineage, theoretical_bound=TheoreticalLowerBound(0, 0, 0)))
    receipt, work = _single_kernel_step(op, hw, invalid, 100)
    assert work.dram.read_bytes == scheduled.read_bytes
    assert work.dram.write_bytes == scheduled.write_bytes
    assert receipt.capture_lineage.value.theoretical_bound.hbm_floor_us == pytest.approx(
        _bus_times(hw, scheduled, scalar=False, physical=True)[2],
    )


def test_dequant_swiglu_floor_reads_int32_accumulator():
    hw = resolve_hardware_env("Ascend910B4")
    spec = MatrixKernelSpec(
        variant="dequant_swiglu_quant", m=512, n=3072, k=0, dtype_a=DTypeCode.INT32, output_dtype=DTypeCode.INT8,
        grouped=Slot.of(GroupedMatrixParams(group_list_type="none")),
    )
    op = _grouped_op(spec, "dequant_swiglu_quant", symbols.DequantSwigluQuant,
                     implementation=symbols.DequantSwigluQuant)
    leaf = GroupedMoeKernel().build_program(op, hw)
    assert leaf.lineage.theoretical_bound.hbm_floor_us == pytest.approx(7.86432)


def test_a3_grouped_floor_can_fit_one_bank_for_one_assignment_per_token():
    hw = resolve_hardware_env("Ascend910_9362")
    group = GroupedMatrixParams(group_list_type="none", routing_valid_tokens=16)
    spec = MatrixKernelSpec(variant="grouped_gemm", m=16, n=1536, k=2048, grouped=Slot.of(group))
    size = 32 * spec.n * spec.k * 2
    weight = TensorPortContract("weight", "ND", DTypeCode.BF16, (16, spec.n, spec.k), (32, spec.n, spec.k),
                                size // 2, size)
    op = replace(_grouped_op(spec), input_ports=(weight,))
    rows, minimum = _groups(op, spec, group)
    assert minimum == 1 < sum(row > 0 for row in rows)
    leaf = GroupedMoeKernel().build_program(op, hw)
    assert leaf.lineage.theoretical_bound.hbm_floor_us == pytest.approx(3.97312)


@pytest.mark.parametrize(("hardware", "tp", "ep", "dp", "seq", "graph"), (
    ("Ascend910B4", 4, 1, 1, 8, "none"),
    ("Ascend910_9362", 2, 4, 2, 4, "decode_only_graph_capture"),
))
def test_qwen_decode_bound_preserves_compulsory_expert_banks(hardware, tp, ep, dp, seq, graph):
    case = compose_case("qwen3-30b-a3b", hardware, options={
        "admission_mode": _PROBE,
        "tp": tp, "ep": ep, "dp": dp, "layers": 1, "graph_capture_mode": graph,
        "prompt_tokens": 244, "output_tokens": 20, "concurrency": seq,
    })
    result = evaluate_step(case, StepRequest("decode", 1, 244, seq, scope="model", admission_mode=_PROBE))
    plan = result.physical_plan
    up, down = (
        next(k for k in result.evaluated_origin.kernels
             if k.family == "grouped_gemm" and k.occurrence_key[-1].endswith(f"expert_{projection}"))
        for projection in ("up", "down")
    )
    for receipt in (up, down):
        assert 0 < receipt.l_star_us <= receipt.duration_us
    kernel = next(op for _, kernels in plan.kernels_by_rank for op in kernels
                  if op.occurrence_key == up.occurrence_key)
    natural = GroupedMoeKernel().build_program(kernel, plan.hardware_env)
    isolated, _ = _single_kernel_step(kernel, plan.hardware_env, natural, up.duration_us)
    assert isolated.l_star_us == pytest.approx(up.l_star_us)
    assert 0 < natural.lineage.theoretical_bound.l_star_us <= up.l_star_us
    assert all(0 <= row.l_star_us <= row.duration_us for row in result.evaluated_origin.kernels)
    # A skewed EP step may be bounded by a peer or by an inter-rank
    # dependency. The sum of rank zero's isolated floors cannot bound it.
    summary = result.evaluated_origin.summary
    assert 0 < summary.l_star_step_us <= summary.step_span_us
    assert summary.l_star_step_us == pytest.approx(max(
        summary.l_star_resource_cut_us, summary.l_star_critical_path_us,
    ))

    assert isinstance(spec := kernel.spec, MatrixKernelSpec)
    group = spec.grouped.value
    assert group.routing_valid_tokens == seq * dp
    rows, minimum = _groups(kernel, spec, group)
    assert minimum == min(128 // ep, -(-spec.m // group.routing_valid_tokens))
    assert minimum <= sum(row > 0 for row in rows)
    quotient, tail = divmod(spec.m, 128 // ep)
    counts = (quotient + 1,) * tail + (quotient,) * (128 // ep - tail)
    balanced_spec = replace(spec, grouped=Slot.of(replace(group, group_list_type="count", group_list=counts)))
    balanced = GroupedMoeKernel().build_program(replace(kernel, spec=balanced_spec), plan.hardware_env)
    assert natural.total_work.hbm_read_bytes < balanced.total_work.hbm_read_bytes
    assert natural.lineage.theoretical_bound.l_star_us < balanced.lineage.theoretical_bound.l_star_us

    # A typed routing realization exposes the token budget even when the group
    # list is absent. Its sampled occupancy leaves room for a tighter floor.
    global_tokens = seq * dp
    global_rows = global_tokens * case.model.top_k
    active = sum(row > 0 for row in counts)
    routing = RoutingRealizationContract(
        "0:0:decode:sampled:0", "skewed" if ep > 1 else "balanced", ep,
        case.model.num_experts, case.model.num_experts, 0, case.model.top_k,
        global_rows, seq, spec.m, counts, active, global_rows / ep, spec.m,
        spec.m / (global_rows / ep), valid_tokens=global_tokens,
    )
    known_spec = replace(spec, grouped=Slot.of(replace(
        group, routing=Slot.of(routing), group_rows=counts, routing_valid_tokens=spec.m,
    )))
    known = GroupedMoeKernel().build_program(replace(kernel, spec=known_spec), plan.hardware_env)
    minimum = case.model.top_k if ep == 1 else -(-spec.m // global_tokens)
    rows_per_bank, tail = divmod(spec.m, minimum)
    minimal_counts = (rows_per_bank + 1,) * tail + (rows_per_bank,) * (minimum - tail)
    minimal_spec = replace(spec, grouped=Slot.of(replace(
        group, group_list_type="count", group_list=minimal_counts,
    )))
    minimal = GroupedMoeKernel().build_program(replace(kernel, spec=minimal_spec), plan.hardware_env)
    assert known.lineage.theoretical_bound.hbm_floor_us == pytest.approx(
        minimal.lineage.theoretical_bound.hbm_floor_us,
    )

    # The same assignment traffic routed through two observed experts.
    explicit = replace(spec, grouped=Slot.of(replace(
        group, group_list_type="cumsum", group_list=(0, spec.m // 2, spec.m // 2, spec.m),
    )))
    exact = GroupedMoeKernel().build_program(replace(kernel, spec=explicit), plan.hardware_env)
    load_weight_bytes = sum(
        stage.hbm_accesses[1].logical_bytes
        for stage in exact.stages
        if stage.stage_id == "load" or stage.stage_id.startswith("load_")
    )
    assert load_weight_bytes == 2 * spec.n * spec.k * 2


@pytest.mark.parametrize(("experts", "assignments", "tokens"), ((128, 64, 8), (32, 19, 8), (32, 16, 4)))
def test_zipf_occupancy_respects_top_k_capacity(experts, assignments, tokens):
    active = zipf_active_experts(experts, assignments, tokens)
    uniform = experts * (1 - (1 - assignments / (tokens * experts)) ** tokens)
    assert -(-assignments // tokens) <= active < uniform
    assert zipf_active_experts(experts, experts * tokens, tokens) == experts


@pytest.mark.parametrize("experts", (64, 128))
def test_no_group_list_occupancy_is_monotone_and_respects_top_k(experts):
    active = []
    for tokens in range(1, 65):
        rows = tokens * 8
        spec = MatrixKernelSpec(m=rows, n=1536, k=2048)
        group = GroupedMatrixParams(group_list_type="none", routing_valid_tokens=tokens)
        physical = (experts, spec.n, spec.k)
        logical = (min(experts, rows), spec.n, spec.k)
        weight = TensorPortContract("weight", "ND", DTypeCode.BF16, logical, physical,
                                    2 * logical[0] * spec.n * spec.k, 2 * experts * spec.n * spec.k)
        op = replace(_grouped_op(spec), input_ports=(weight,))
        counts, minimum = _groups(op, spec, group)
        used = sum(row > 0 for row in counts)
        assert sum(counts) == rows and max(counts) <= tokens
        assert minimum == 8 and minimum <= used <= experts
        active.append(used)
    assert active[0] == 8
    assert active == sorted(active)


def test_a3_ep4_expert_up_preserves_declared_occupancy_at_saturation():
    case = compose_case("qwen3-30b-a3b", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "tp": 2, "ep": 4, "dp": 2, "layers": 1, "graph_capture_mode": "decode_only_graph_capture",
    })
    banks = []
    for seq in (20, 22):
        result = evaluate_step(case, StepRequest("decode", 1, 244, seq, scope="model", admission_mode=_PROBE))
        up = next(k for k in result.evaluated_origin.kernels if k.occurrence_key[2:] == (0, "s0.l0.expert_up"))
        op = next(k for _, kernels in result.physical_plan.kernels_by_rank for k in kernels
                  if k.occurrence_key == up.occurrence_key)
        assert isinstance(spec := op.spec, MatrixKernelSpec)
        counts, _ = _groups(op, spec, spec.grouped.value)
        weight = next(port for port in op.input_ports if port.port_name == "weight")
        active = sum(row > 0 for row in counts)
        assert sum(counts) == spec.m and max(counts) <= seq * 2
        assert active == spec.grouped.value.declared_active_banks == weight.logical_shape[0]
        assert len(counts) == weight.physical_shape[0] == case.model.num_experts // 4
        banks.append(active)
    assert banks[0] < banks[1] == case.model.num_experts // 4


def test_forced_eplb_uses_balanced_runtime_rows_on_supported_topology():
    options = {
        "tp": 1, "dp": 4, "ep": 4, "layers": 1, "graph_capture_mode": "decode_only_graph_capture",
        "prompt_tokens": 244, "output_tokens": 20, "concurrency": 4,
    }
    first_grouped = []
    for forced in (False, True):
        case = compose_case("qwen3-30b-a3b", "Ascend910B4", options={"admission_mode": _PROBE, **options, "enable_force_eplb": forced})
        result = evaluate_step(case, StepRequest("decode", 1, 244, 4, scope="model", admission_mode=_PROBE))
        row = next(k for k in result.evaluated_origin.kernels if k.family == "grouped_gemm")
        assert 0 <= row.l_star_us <= row.duration_us
        first_grouped.append(row)
        if forced:
            op = next(k for _, kernels in result.physical_plan.kernels_by_rank for k in kernels
                      if k.occurrence_key == row.occurrence_key)
            assert isinstance(op.spec, MatrixKernelSpec)
            rows = op.spec.grouped.value.group_rows
            assert len(rows) == 32 and sum(rows) == 32
            assert rows == (2, 1, 1, 1, 1, 1, 1, 1, 0, *(1,) * 23)
    natural, balanced = first_grouped
    assert balanced.l_star_us > natural.l_star_us
    assert balanced.duration_us > natural.duration_us
