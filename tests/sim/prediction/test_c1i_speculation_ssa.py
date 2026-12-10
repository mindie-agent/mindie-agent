# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sub-Wave C3a speculation SSA, global AG023==0, and affine legalization tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.spine import LinearShardingPlan, LinearShardingRole
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedInvocation
from mindie_agent.sim.ir.affine_legalize import (
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    MaterializeGlueOpWitness,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    SequenceParallelPolicy,
    SpeculativeExecutionPolicy,
)
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpShardingContract,
    PortBindingRecord,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.speculation import (
    _build_fused_eh_norm_op,
    _configured_draft_proposal_tokens,
    _declared_draft_mode,
    _draft_sp_enabled,
    _draft_step_runtime,
    _explicit_spec_method,
    _lmhead_tp_pad_rows,
    _resolve_draft_c8_arch,
    _rewrite_mtp_sp_exit,
    _spec_method,
)
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest
from mindie_agent.sim.schema.workload import RequestView
from scripts.ci.sim._arch_governance_ratchet import _scan_ag023, _scan_ag025

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9382"
_OWNED_SPECULATION_PATH = "mindie_agent/sim/prediction/frontend/speculation.py"
_BITS_PER_BYTE = 8
_BF16_BITS = 16
_DUAL_FACTOR = 2
_HIDDEN_4096 = 4096
_LOCAL_ROWS_8 = 8
_GLOBAL_ROWS_16 = 16
_TRIM_ROWS_12 = 12
_SINGLE_ROW = 1
_TP2 = 2
_TP4 = 4
_EP4 = 4
_DP2 = 2
_LAYERS_16 = 16
_PROMPT_4K = 4096
_OUTPUT_48 = 48
_BATCH_4 = 4
_MTP_STEPS_3 = 3
_QUERY_TOKENS_4 = 4
_MEGAMOE_3 = 3
_MAX_SEQS_64 = 64
_VALID_ROWS_10 = 10
_K_STEPS_4 = 4
_EXPECTED_PAD_ROWS = _MAX_SEQS_64 * _K_STEPS_4
_CONTEXT_512 = 512
_EXPECTED_REWRITTEN_TAIL_LEN = 5
_EXPECTED_SLICE_REALIZATIONS = 2


def _compile_case(
    case: Case,
    step: StepRequest,
) -> tuple[ResolvedInvocation, PhysicalKernelPlan, tuple[PhysicalKernelOp, ...]]:
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return invocation, plan, plan.kernels_by_rank[0][1]


def _make_mtp_sp_tail(
    *,
    local_rows: int,
    global_rows: int,
    hidden_size: int,
    rows: int,
    trim_family: str | None = None,
) -> tuple[list[OpSpec], str]:
    tp = global_rows // local_rows
    requests = ("req0",)
    ffn_out = vector_op(
        op_id="draft0.s0.l0.join", deps=("draft0.s0.l0.norm2",), stage=0, layer=0,
        requests=requests, elements=local_rows * hidden_size, ops_per_element=1,
        dtype="bf16", family="add", phase="draft", recipe="join",
        shape=Slot.of((local_rows, hidden_size)),
    )
    res_src = vector_op(
        op_id="draft0.s0.l0.norm2", deps=("draft0.s0.l0.o_proj",), stage=0, layer=0,
        requests=requests, elements=local_rows * hidden_size, ops_per_element=5,
        dtype="bf16", family="add_rmsnorm", phase="draft", recipe="add_rmsnorm",
        shape=Slot.of((local_rows, hidden_size)),
    )
    residual_op = vector_op(
        op_id="draft0.s0.l0.ffn_residual",
        deps=(ffn_out.op_id, res_src.op_id),
        stage=0,
        layer=0,
        requests=requests,
        elements=local_rows * hidden_size,
        ops_per_element=1,
        dtype="bf16",
        family="add",
        phase="draft",
        recipe="residual_add",
        shape=Slot.of((local_rows, hidden_size)),
        ports=OpPortContract(
            input_bindings=Slot.of((
                PortBindingRecord(NodeId(ffn_out.op_id), PortName("output")),
                PortBindingRecord(NodeId(res_src.op_id), PortName("residual")),
            )),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                structure_block=Slot.of("ffn"),
                structure_role=Slot.of("residual"),
            ),
        ),
    )
    gather_op = comm_op(
        op_id="draft0.sp_output_gather",
        deps=(residual_op.op_id,),
        stage=0,
        layer=-1,
        requests=requests,
        family="allgather",
        phase="draft",
        recipe="sp_output_gather",
        dtype="bf16",
        link_bytes=global_rows * hidden_size * dtype_bytes("bf16") * (tp - 1) / tp,
        shape=(global_rows, hidden_size),
        ports=OpPortContract(
            input_shape=Slot.of((local_rows, hidden_size)),
            output_shape=Slot.of((global_rows, hidden_size)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId(residual_op.op_id)),)),
            materialization_reason=Slot.of("materialize"),
        ),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")),
            sequence_parallel=Slot.of(SequenceParallelDeclaration(
                enabled=True, axis=Slot.of(AxisName("tp")), degree=Slot.of(tp), gathered=Slot.of(True),
            )),
        ),
    )
    ops: list[OpSpec] = [res_src, ffn_out, residual_op, gather_op]
    previous = gather_op.op_id
    if trim_family is not None:
        trim_op = vector_op(
            op_id="draft0.sp_output_trim",
            deps=(gather_op.op_id,),
            stage=0,
            layer=-1,
            requests=requests,
            elements=rows * hidden_size,
            ops_per_element=0,
            dtype="bf16",
            family=trim_family,
            phase="draft",
            recipe="sp_output_trim",
            shape=Slot.of((rows, hidden_size)),
            ports=OpPortContract(
                control_edges=Slot.of((ControlEdgeRecord(NodeId("draft0.sp_guard")),)),
            ),
        )
        ops.append(trim_op)
        previous = trim_op.op_id
    return ops, previous


def test_c1i_global_ag023_zero_and_speculation_ag025_zero() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    global_ag023 = _scan_ag023(repo_root)
    assert global_ag023 == [], f"Expected global AG023 == 0, got: {global_ag023}"
    shape_hits, opspec_hits = _scan_ag025(repo_root)
    spec_shape_hits = [
        finding for finding in shape_hits
        if finding.path.as_posix() == _OWNED_SPECULATION_PATH
    ]
    spec_opspec_hits = [
        finding for finding in opspec_hits
        if finding.path.as_posix() == _OWNED_SPECULATION_PATH
    ]
    assert spec_shape_hits == [], f"Expected speculation.py AG025 shapes == 0, got: {spec_shape_hits}"
    assert spec_opspec_hits == [], f"Expected speculation.py AG025 opspecs == 0, got: {spec_opspec_hits}"


def test_c1i_fused_eh_norm_emits_true_ssa_vector_and_preserves_deps() -> None:
    for deps in (
        ("draft0.embedding",),
        ("draft0.embedding", "target.hidden"),
        ("draft0.embedding", "draft0.features_from12", "target.hidden"),
    ):
        op = _build_fused_eh_norm_op(
            op_id="draft0.eh_norm",
            deps=deps,
            stage=0,
            requests=("req0",),
            rows=_BATCH_4,
            hidden_size=_HIDDEN_4096,
            dtype="bf16",
            phase="draft",
        )
        expected_out = (_BATCH_4, _DUAL_FACTOR * _HIDDEN_4096)
        assert op.family == "rmsnorm"
        assert op.recipe == "draft_eh_norm"
        assert op.deps == deps
        assert op.semantics.present and isinstance(op.semantics.value, VectorSemantics)
        assert op.semantics.value.independent_rows == _BATCH_4
        assert tuple(port.port.value for port in op.ports.tensor_inputs) == (
            "pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr",
        )
        assert tuple(port.port.value for port in op.ports.tensor_outputs) == ("out_ptr",)
        assert op.ports.output_layout.present
        assert op.ports.output_layout.value.shape == Slot.of(expected_out)
        assert op.ports.output_layout.value.storage_shape == Slot.of(expected_out)
        assert op.ports.output_shape == Slot.of(expected_out)
        assert op.execution.lowering.native_kind.value.value == "_fused_eh_norm_kernel"
        assert op.execution.lowering.native_call.value.abi_id.value == "_fused_eh_norm_kernel"


@pytest.mark.parametrize(
    ("local_rows", "global_rows", "rows", "trim_family"),
    [
        (_LOCAL_ROWS_8, _GLOBAL_ROWS_16, _GLOBAL_ROWS_16, None),
        (_LOCAL_ROWS_8, _GLOBAL_ROWS_16, _TRIM_ROWS_12, "tensor_view"),
        (_SINGLE_ROW, _TP2, _SINGLE_ROW, "tensor_view"),
    ],
)
def test_c1i_mtp_sp_exit_emits_ssa_chain_and_legalizes_to_two_aclnn_slices(
    local_rows: int,
    global_rows: int,
    rows: int,
    trim_family: str | None,
) -> None:
    body_ops, previous = _make_mtp_sp_tail(
        local_rows=local_rows,
        global_rows=global_rows,
        hidden_size=_HIDDEN_4096,
        rows=rows,
        trim_family=trim_family,
    )
    rewritten, tail_id, normalized = _rewrite_mtp_sp_exit(
        body_ops,
        previous,
        prefix="draft0.",
        stage=0,
        requests=("req0",),
        rows=rows,
        hidden_size=_HIDDEN_4096,
        dtype="bf16",
        phase="draft",
    )
    assert normalized is True
    assert tail_id == "draft0.final_norm"
    assert len(rewritten) == _EXPECTED_REWRITTEN_TAIL_LEN
    op_ids = [op.op_id for op in rewritten]
    assert "draft0.sp_hidden_split" not in op_ids
    assert "draft0.sp_residual_split" not in op_ids
    assert op_ids[-3:] == [
        "draft0.sp_residual_concat",
        "draft0.sp_output_gather",
        "draft0.final_norm",
    ]
    concat_op, gathered_op, final_norm = rewritten[-3:]

    concat_width = _DUAL_FACTOR * _HIDDEN_4096
    assert concat_op.semantics.present and isinstance(concat_op.semantics.value, VectorSemantics)
    assert concat_op.ports.output_layout.value.storage_shape == Slot.of((local_rows, concat_width))
    assert concat_op.ports.output_shape == Slot.of((local_rows, concat_width))
    assert concat_op.execution.lowering.aclnn_symbol.value.value == cann_symbols.Cat
    bindings = {b.producer.value: b.port.value for b in concat_op.ports.input_bindings.value}
    assert bindings == {"draft0.s0.l0.join": "output", "draft0.s0.l0.norm2": "residual"}

    assert gathered_op.deps == ("draft0.sp_residual_concat",)
    assert gathered_op.ports.output_layout.value.storage_shape == Slot.of((global_rows, concat_width))
    assert gathered_op.ports.output_shape == Slot.of((global_rows, concat_width))
    assert gathered_op.ports.materialization_reason == Slot.of("materialize")
    assert gathered_op.ports.control_edges == Slot.of((
        ControlEdgeRecord(
            NodeId("draft0.sp_residual_concat"),
            rewritten_from=Slot.of(NodeId("draft0.s0.l0.ffn_residual")),
        ),
    ))

    assert final_norm.semantics.present and isinstance(final_norm.semantics.value, NormPointwiseSemantics)
    assert final_norm.ports.output_layout.value.storage_shape == Slot.of((rows, _HIDDEN_4096))
    assert final_norm.ports.output_shape == Slot.of((rows, _HIDDEN_4096))
    assert tuple(p.port.value for p in final_norm.ports.tensor_outputs) == ("norm", "residual", "rstd")
    expected_controls = (
        Slot.of((ControlEdgeRecord(NodeId("draft0.sp_guard")),))
        if trim_family is not None
        else EMPTY_SLOT
    )
    assert final_norm.ports.control_edges == expected_controls

    realizations = final_norm.ports.affine_realizations
    assert len(realizations) == _EXPECTED_SLICE_REALIZATIONS
    assert tuple(r.port_name for r in realizations) == ("x", "residual")
    assert tuple(r.intent for r in realizations) == ("slice", "slice")
    assert tuple(r.shared_temporary for r in realizations) == (
        "draft0.sp_hidden_split",
        "draft0.sp_residual_split",
    )
    assert realizations[0].source.value.base_offset_bits == 0
    assert realizations[1].source.value.base_offset_bits == _HIDDEN_4096 * _BF16_BITS
    assert realizations[0].source.value.domain_shape == (rows, _HIDDEN_4096)
    assert realizations[1].source.value.domain_shape == (rows, _HIDDEN_4096)

    # Legalize both realizations directly through affine_legalize and verify byte conservation.
    producer_bits = global_rows * concat_width * _BF16_BITS
    producer_layout = BitAffineLayout(
        alloc_id="draft0.sp_output_gather.output",
        alloc_bits=producer_bits,
        alloc_align_bits=_BF16_BITS,
        offset_bits=0,
        shape=(global_rows, concat_width),
        strides_bits=(concat_width * _BF16_BITS, _BF16_BITS),
        elem_bits=_BF16_BITS,
        dtype=DTypeCode.BF16,
    )
    auth = AuthorizedBitRegion("draft0.sp_output_gather", "output", 0, 0, producer_bits)
    expected_payload = rows * _HIDDEN_4096 * int(dtype_bytes("bf16"))
    for realization in realizations:
        verdict = legalize_affine_edge(
            producer_layout,
            auth,
            ConsumerPortContract(
                consumer_op_id=final_norm.op_id,
                port_name=realization.port_name,
                required_dtype=DTypeCode.BF16,
                required_align_bits=_BITS_PER_BYTE,
                realization=Slot.of(realization),
            ),
        )
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.kind == "Slice"
        assert len(verdict.before_stages) == 1
        stage = verdict.before_stages[0]
        assert stage.aclnn_symbol == cann_symbols.Slice
        assert stage.source.payload_bytes == expected_payload
        assert stage.destination.payload_bytes == expected_payload


def test_c1i_mtp_sp_exit_ignores_barrier_trim_guard() -> None:
    body_ops, previous = _make_mtp_sp_tail(
        local_rows=_LOCAL_ROWS_8,
        global_rows=_GLOBAL_ROWS_16,
        hidden_size=_HIDDEN_4096,
        rows=_TRIM_ROWS_12,
        trim_family="barrier",
    )
    rewritten, tail_id, normalized = _rewrite_mtp_sp_exit(
        body_ops,
        previous,
        prefix="draft0.",
        stage=0,
        requests=("req0",),
        rows=_TRIM_ROWS_12,
        hidden_size=_HIDDEN_4096,
        dtype="bf16",
        phase="draft",
    )
    assert normalized is False
    assert tail_id == previous
    assert rewritten == body_ops


def test_c1i_typed_feature_essence_and_software_fields_take_precedence() -> None:
    essence = EngineFeatureEssenceIR(
        sequence_parallel=SequenceParallelPolicy(enabled=True),
        speculative=SpeculativeExecutionPolicy(
            method="dspark",
            draft_mode="dspark",
            num_speculative_tokens=_MTP_STEPS_3,
            acceptance_mode="uniform_geometric",
        ),
    )
    runtime = Software(
        max_num_seqs=_MAX_SEQS_64,
        parallel=ParallelSpec(
            tp=_TP4,
            ep=_EP4,
            linear_sharding=LinearShardingPlan(((LinearShardingRole.LOGITS, _TP4),)),
        ),
        metadata=(
            ("spec_method", "mtp"),
            ("draft_mode", "mtp"),
            ("draft_proposal_tokens", 1),
            ("sequence_parallel", {"implementation": "legacy_sp"}),
        ),
        engine_feature_essence=Slot.of(essence),
    )
    assert _explicit_spec_method(runtime) == "dspark"
    assert _spec_method(runtime) == "dspark"
    assert _declared_draft_mode(runtime) == Slot.of("dspark")
    assert _configured_draft_proposal_tokens(runtime) == _MTP_STEPS_3
    assert _lmhead_tp_pad_rows(runtime, _VALID_ROWS_10, max_k=_K_STEPS_4) == _EXPECTED_PAD_ROWS

    hw_a5 = Hardware(name=_A5, dies=(), arch_family="A5")
    assert _resolve_draft_c8_arch(
        Software(metadata=(("arch_family", "a3"),)),
        hw_a5,
    ) == "a5"
    hw_generic = Hardware(name="generic_npu", dies=(), arch_family="generic")
    assert _resolve_draft_c8_arch(
        Software(metadata=(("arch_family", "a5"),)),
        hw_generic,
    ) == ""

    # Explicit draft_mode="none" disables speculation even when stale runtime.metadata is present.
    disabled_essence = EngineFeatureEssenceIR(
        speculative=SpeculativeExecutionPolicy(
            method="none",
            draft_mode="none",
            num_speculative_tokens=0,
        ),
    )
    disabled_runtime = Software(
        metadata=(
            ("spec_method", "mtp"),
            ("draft_mode", "mtp"),
            ("draft_proposal_tokens", _MTP_STEPS_3),
            ("num_speculative_tokens", _MTP_STEPS_3),
        ),
        engine_feature_essence=Slot.of(disabled_essence),
    )
    assert _explicit_spec_method(disabled_runtime) == "none"
    assert _spec_method(disabled_runtime) == "none"
    assert _declared_draft_mode(disabled_runtime) == Slot.of("none")
    assert _configured_draft_proposal_tokens(disabled_runtime) == 0

    model = load_model("glm-5.3-flash")
    draft = optional_draft_spec(model, "mtp")
    assert draft is not None
    assert _draft_sp_enabled(runtime, draft, is_dspark=True) is True

    # Stripping SP for a draft step synchronizes kernels, metadata, AND engine_feature_essence.
    view = RequestView("req0", 1, _CONTEXT_512, True, "decode")
    stripped, _, _ = _draft_step_runtime(
        replace(runtime, kernels={"sequence_parallel": {"implementation": "sp"}}),
        draft,
        (view,),
        (view,),
        1,
        replay_scope="none",
        external_context=True,
        keep_draft_sp=False,
    )
    assert "sequence_parallel" not in stripped.kernels
    assert all(key != "sequence_parallel" for key, _ in stripped.metadata)
    assert stripped.engine_feature_essence.value.sequence_parallel.enabled is False


def test_c1i_glm53_a5_and_a3_mtp3_sp_affine_legalization_and_work_conservation() -> None:
    a5_case = api.compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP2,
        "tp": _TP2,
        "ep": _EP4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_48,
        "concurrency": _BATCH_4,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS_3,
        "enable_fused_mc2": _MEGAMOE_3,
        "installed_providers": ["cann_ops_transformer"],
    })
    step = StepRequest("decode", _QUERY_TOKENS_4, _PROMPT_4K, _BATCH_4, scope="model", admission_mode=_PROBE)
    invocation, _, kernels = _compile_case(a5_case, step)
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    ordered_draft0 = [
        kernel.occurrence_key[-1] for kernel in kernels
        if kernel.occurrence_key[-1].startswith("draft0.")
    ]
    expected_chain = (
        "draft0.eh_norm",
        "draft0.features",
        "draft0.s0.l0.norm1",
        "draft0.s0.l0.attention.sp_gather",
        "draft0.s0.l0.output_reduce.reduce_scatter",
        "draft0.s0.l0.norm2",
        "draft0.sp_residual_concat",
        "draft0.sp_output_gather",
        "draft0.final_norm.affine.before.x.0",
        "draft0.final_norm.affine.before.residual.0",
        "draft0.final_norm",
    )
    positions = [ordered_draft0.index(name) for name in expected_chain]
    assert positions == sorted(positions)
    assert "draft0.sp_hidden_split" not in by_name
    assert "draft0.sp_residual_split" not in by_name
    assert by_name["draft0.sp_residual_concat"].abi_binding.aclnn_symbol == cann_symbols.Cat
    assert by_name["draft0.final_norm.affine.before.x.0"].abi_binding.aclnn_symbol == cann_symbols.Slice
    assert by_name["draft0.final_norm.affine.before.residual.0"].abi_binding.aclnn_symbol == cann_symbols.Slice
    assert by_name["draft0.final_norm"].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
    assert tuple(port.port_name for port in by_name["draft0.final_norm"].input_ports) == (
        "x", "residual", "gamma",
    )
    for slice_name in (
        "draft0.final_norm.affine.before.x.0",
        "draft0.final_norm.affine.before.residual.0",
    ):
        spec = by_name[slice_name].spec
        assert isinstance(spec, VectorNormKernelSpec)
        assert spec.variant == "affine_transfer"
        assert spec.affine_transfer.present
        assert spec.affine_transfer.value.kind == "Slice"

    # Confirm _rank_inputs records both Slice MaterializeGlueOpWitnesses on draft0.final_norm.
    rank_entry = RankOps(0, invocation.graphs[0])
    rank_info = _rank_inputs(rank_entry)
    for port_name in ("x", "residual"):
        verdict = rank_info.affine.verdicts[("draft0.final_norm", port_name)]
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.kind == "Slice"

    # Also verify A3 W8A8 MTP3 + SP compiles cleanly with affine Slice x2 and work conservation.
    a3_case = api.compose_case("glm-5.3-flash", _A3, options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8",
        "dp": _DP2,
        "tp": _TP2,
        "ep": _EP4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_48,
        "concurrency": _BATCH_4,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS_3,
        "installed_providers": ["cann_ops_transformer"],
    })
    _, _, a3_kernels = _compile_case(a3_case, step)
    a3_by_name = {kernel.occurrence_key[-1]: kernel for kernel in a3_kernels}
    assert a3_by_name["draft0.final_norm.affine.before.x.0"].abi_binding.aclnn_symbol == cann_symbols.Slice
    assert a3_by_name["draft0.final_norm.affine.before.residual.0"].abi_binding.aclnn_symbol == cann_symbols.Slice
    assert a3_by_name["draft0.final_norm"].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
