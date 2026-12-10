# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA/typed-builder regressions for CP and collective frontend modules."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    FusionPassFeatureConfig,
    GraphCaptureFeatureConfig,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    ResolvedFeaturePlan,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.collective_builders import (
    vocab_collective,
    vocab_embedding,
    vocab_local_rows,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    rewrite_quantized_allreduce,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_output_exchange_combine,
    emit_dcp_query_gather,
    emit_pcp_kv_allgather,
)
from mindie_agent.sim.prediction.frontend.ports import _reshard_for_collective_op
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest
from scripts.ci.sim._arch_governance_ratchet import _scan_ag025

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

pytestmark = pytest.mark.tier0


def _feature_plan(*, qar_dtype: Literal["none", "int8", "mxfp8"] = "int8", min_numel: int = 1) -> ResolvedFeaturePlan:
    return ResolvedFeaturePlan(
        stack_id="vllm-ascend",
        feature_track="shipping",
        phase="decode",
        role="colocated",
        features=(),
        capture=GraphCaptureFeatureConfig(),
        parallel=ParallelShardingFeatureConfig(
            quantized_allreduce_dtype=qar_dtype,
            quantized_allreduce_min_numel=min_numel,
        ),
        moe=MoeRoutingFeatureConfig(),
        fusions=FusionPassFeatureConfig(),
        speculative=SpeculativeRecurrentFeatureConfig(),
        serving=ServingAndOffloadFeatureConfig(),
        essence=EngineFeatureEssenceIR(),
    )


def test_vocab_collective_ssa_and_alltoall_reshard_parity() -> None:
    parallel = ParallelSpec(tp=1, dp=4, ep=4)
    ag = vocab_collective(
        op_id="embedding_vocab_gather", deps=("embedding_pad",), stage=0, requests=("req",),
        phase="decode", dtype="int32", ranks=4, rows=8, width=1, family="allgather", stride=1,
    )
    assert ag.local_shape == (32, 1)
    assert ag.ports.tensor_inputs[0].shape == Slot.of((8, 1))
    assert ag.ports.tensor_outputs[0].shape == Slot.of((32, 1))
    assert ag.semantics.present and isinstance(ag.semantics.value, CollectiveSemantics)
    assert ag.semantics.value.collective_kind == "allgather"
    ag_action = _reshard_for_collective_op(ag, parallel)
    assert ag_action is not None
    assert (ag_action.kind, ag_action.axis, ag_action.group_width) == ("allgather", "local_tp", 4)
    assert ag_action.directional_bytes_per_rank == 3 * 8 * 4

    rs = vocab_collective(
        op_id="embedding_vocab_scatter", deps=("embedding",), stage=0, requests=("req",),
        phase="decode", dtype="bf16", ranks=4, rows=8, width=64, family="reduce_scatter", stride=1,
    )
    assert rs.local_shape == (8, 64)
    assert rs.ports.tensor_inputs[0].shape == Slot.of((32, 64))
    assert rs.ports.tensor_outputs[0].shape == Slot.of((8, 64))
    rs_action = _reshard_for_collective_op(rs, parallel)
    assert rs_action is not None
    assert (rs_action.kind, rs_action.axis, rs_action.group_width) == ("reduce_scatter", "local_tp", 4)
    assert rs_action.directional_bytes_per_rank == 3 * 8 * 64 * 2

    a2a = vocab_collective(
        op_id="logits_vocab_gather", deps=("logits",), stage=0, requests=("req",),
        phase="decode", dtype="bf16", ranks=4, rows=8, width=128, family="alltoall", stride=1,
    )
    assert a2a.local_shape == (8, 512)
    assert not a2a.ports.input_shape.present
    assert not a2a.ports.output_shape.present
    assert a2a.ports.tensor_inputs[0].shape == Slot.of((32, 128))
    assert a2a.ports.tensor_outputs[0].shape == Slot.of((8, 512))
    assert a2a.sharding.local_tp_applied == Slot.of(True)
    a2a_action = _reshard_for_collective_op(a2a, parallel)
    assert a2a_action is not None
    assert (a2a_action.kind, a2a_action.axis, a2a_action.group_width) == ("alltoall", "local_tp", 4)
    assert a2a_action.directional_bytes_per_rank == 3 * 8 * 128 * 2


def test_vocab_local_rows_narrows_via_ssa_zero_copy_view() -> None:
    source = vector_op(
        op_id="embedding_vocab_scatter", deps=(), stage=0, layer=-1, requests=("req",),
        elements=32 * 64, ops_per_element=0, dtype="bf16", family="elementwise",
        phase="decode", recipe="ring_reduce_scatter", shape=Slot.of((32, 64)),
    )
    view = vocab_local_rows(source, op_id="embedding_local_rows", rows=5, width=64)
    assert view.family == "view"
    assert view.dtype == "bf16"
    assert view.local_shape == (5, 64)
    assert view.ports.materialization == Slot.of("view")
    assert len(view.ports.affine_realizations) == 1
    assert view.ports.affine_realizations[0].source.value.domain_shape == (5, 64)
    prepared = _rank_inputs(RankOps(0, (source, view)))
    assert not prepared.affine.transfers


def test_vocab_embedding_typed_ports_and_localtp_spine_closure() -> None:
    pad, gathered, lookup, restored, local = vocab_embedding(
        deps=("iteration_input",), requests=("req",), phase="decode", dtype="bf16",
        ranks=4, rows=2, padded_rows=8, hidden=64, stride=1,
    )
    assert (pad.op_id, gathered.op_id, lookup.op_id, restored.op_id, local.op_id) == (
        "embedding_pad", "embedding_vocab_gather", "embedding",
        "embedding_vocab_scatter", "embedding_local_rows",
    )
    assert not lookup.ports.input_shape.present
    assert not lookup.ports.output_shape.present
    assert lookup.ports.tensor_inputs[0].port == PortName("indices")
    assert lookup.ports.tensor_inputs[0].dtype == Slot.of(DTypeCode.INT32)
    assert lookup.ports.tensor_inputs[0].shape == Slot.of((32, 1))
    assert lookup.ports.tensor_outputs[0].port == PortName("output")
    assert lookup.ports.tensor_outputs[0].dtype == Slot.of(DTypeCode.BF16)
    assert lookup.ports.tensor_outputs[0].shape == Slot.of((32, 64))
    assert local.local_shape == (2, 64)

    case = compose_case("qwen3-30b-a3b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 4, "ep": 4, "quant": "bf16",
        "graph_capture_mode": "none", "scoped_tp_config": {"embedding_tp": 4, "lmhead_tp": 4},
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", context=32, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean


def test_pcp_kv_allgather_ssa_shape_and_ports_reshard() -> None:
    gather = emit_pcp_kv_allgather(
        op_id="s0.l0.kv_gather", source="s0.l0.rope", stage=0, layer=0,
        requests=("req",), phase="prefill", rows=64, width=128, pcp=2, dtype="bf16",
    )
    assert gather.local_shape == (128, 128)
    assert gather.semantic_shape == (128, 128)
    assert gather.ports.tensor_inputs[0].shape == Slot.of((64, 128))
    assert gather.ports.tensor_outputs[0].shape == Slot.of((128, 128))
    assert gather.sharding.pcp_peer_rows == Slot.of(64)
    assert gather.semantics.present and isinstance(gather.semantics.value, CollectiveSemantics)
    assert gather.semantics.value.comm_domain == "pcp"
    action = _reshard_for_collective_op(gather, ParallelSpec(tp=2, pcp=2))
    assert action is not None
    assert (action.kind, action.axis, action.group_width) == ("allgather", "pcp", 2)
    assert action.directional_bytes_per_rank == 64 * 128 * 2


def test_dcp_query_gather_vector_pack_and_physical_padded_dp_allgather() -> None:
    ops: list[OpSpec] = []
    last, eff_heads, eff_rows = emit_dcp_query_gather(
        ops, prefix="s0.l0", stage=0, layer=0, requests=("req",), mode="decode",
        deps=("s0.l0.q_absorb", "s0.l0.rotary"), rows=2, local_heads=16, head_width=576,
        act_dtype="bf16", tp_gather=2, dp_width=2, pack_inputs=True, peer_rows=(2, 6),
    )
    assert (last, eff_heads, eff_rows) == ("s0.l0.dcp_dp_query_allgather", 32, 8)
    pack, tp_ag, dp_ag = ops
    assert pack.local_shape == (2, 16, 576)
    assert pack.padded_shape == (2, 16, 576)
    assert pack.launch_shape == (2, 16, 576)
    assert pack.notes == ()
    expected_pack_bytes = float(2 * 16 * 576 * 2)
    assert pack.mte2_bytes == expected_pack_bytes
    assert pack.mte3_bytes == expected_pack_bytes
    assert pack.hbm_bytes == 2.0 * expected_pack_bytes
    assert pack.execution.lowering.kernel.value.value == "_q_gather_prep_head_major_kernel"

    assert tp_ag.local_shape == (2, 32, 576)
    assert dp_ag.semantic_shape == (8, 32, 576)
    assert dp_ag.local_shape == (8, 32, 576)
    assert dp_ag.padded_shape == (12, 32, 576)
    assert dp_ag.launch_shape == (12, 32, 576)

    parallel = ParallelSpec(tp=2, dp=2, dcp=4)
    tp_action = _reshard_for_collective_op(tp_ag, parallel)
    assert tp_action is not None
    assert (tp_action.kind, tp_action.axis, tp_action.group_width) == ("allgather", "dcp", 2)
    assert tp_action.directional_bytes_per_rank == 2 * 16 * 576 * 2


def test_dcp_output_exchange_and_lse_merge_cast_ssa_semantics() -> None:
    ops_fast: list[OpSpec] = []
    last_fast = emit_dcp_output_exchange_combine(
        ops_fast, prefix="s0.l0", stage=0, layer=0, requests=("req",), mode="decode",
        deps=("s0.l0.latent_attention_batch",), rows=4, local_heads=32, v_dim=512,
        act_dtype="bf16", pcp_factor=1, tp_gather=2, dp_width=1,
    )
    assert last_fast == "s0.l0.dcp_lse_merge_cast"
    pack, a2a, merge, cast = ops_fast
    assert pack.local_shape == (4, 64, 512)
    assert pack.padded_shape == (4, 64, 512)
    assert pack.launch_shape == (4, 64, 512)
    assert pack.notes == ()
    assert pack.execution.lowering.kernel.value.value == "_pack_token_peer"
    assert a2a.local_shape == (4, 32, 512)
    assert merge.family == "attention_merge" and merge.dtype == "fp32"
    assert merge.local_shape == (4, 32, 512)
    assert merge.padded_shape == (4, 32, 512)
    assert merge.launch_shape == (4, 32, 512)
    assert merge.notes == ()
    assert merge.execution.kernels.value.dcp_lse_merge.present
    assert cast.family == "cast" and cast.dtype == "bf16"
    assert cast.local_shape == (4, 32, 512)
    assert cast.padded_shape == (4, 32, 512)
    assert cast.launch_shape == (4, 32, 512)
    assert cast.notes == ()
    assert cast.semantics.present and isinstance(cast.semantics.value, VectorSemantics)
    cast_term = cast.semantics.value.terms[0]
    assert (cast_term.kind, cast_term.operation) == ("cast", "convert")
    assert cast_term.conversion.value.src_dtype == DTypeCode.FP32
    assert cast_term.conversion.value.dst_dtype == DTypeCode.BF16
    elems = 4 * 32 * 512
    assert cast.mte2_bytes == float(elems * 4)
    assert cast.mte3_bytes == float(elems * 2)
    assert cast.vector_ops == float(elems)

    a2a_action = _reshard_for_collective_op(a2a, ParallelSpec(tp=2, dcp=2))
    assert a2a_action is not None
    assert (a2a_action.kind, a2a_action.axis, a2a_action.group_width) == ("alltoall", "dcp", 2)
    assert a2a_action.directional_bytes_per_rank == 4 * 32 * (512 * 2 + 4)

    ops_pcp: list[OpSpec] = []
    last_pcp = emit_dcp_output_exchange_combine(
        ops_pcp, prefix="s0.l0", stage=0, layer=0, requests=("req",), mode="decode",
        deps=("s0.l0.latent_attention_batch",), rows=4, local_heads=32, v_dim=512,
        act_dtype="bf16", pcp_factor=2, tp_gather=2, dp_width=1,
    )
    assert last_pcp == "s0.l0.dcp_lse_merge"
    assert [op.op_id for op in ops_pcp] == [
        "s0.l0.dcp_output_pack", "s0.l0.dcp_output_alltoall",
        "s0.l0.dcp_pcp_allgather", "s0.l0.dcp_lse_merge",
    ]


def test_quantized_allreduce_typed_machine_and_feature_plan_without_metadata() -> None:
    runtime = Software(parallel=ParallelSpec(tp=4), metadata=())
    a2_machine = Hardware("Ascend910B4", (), (), arch_family="A2")
    a3_machine = Hardware("Ascend910_9382", (), (), arch_family="A3")
    ar = comm_op(
        op_id="s0.l0.tp_attn", deps=("s0.l0.o_proj",), stage=0, layer=0, requests=("req",),
        family="allreduce", phase="decode", recipe="catalog_tp_allreduce", dtype="bf16",
        link_bytes=2.0 * 3.0 / 4.0 * 16 * 128 * 2, shape=(16, 128),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
    )
    rewritten = rewrite_quantized_allreduce(
        (ar,), runtime, "bf16", machine=a2_machine, feature_plan=_feature_plan(qar_dtype="int8", min_numel=1),
    )
    assert [op.op_id for op in rewritten] == [
        "s0.l0.tp_attn.quant_ar_amax",
        "s0.l0.tp_attn.quant_ar_amax_sync",
        "s0.l0.tp_attn.quant_ar_quant",
        "s0.l0.tp_attn.quant_ar_int8_reduce",
        "s0.l0.tp_attn",
    ]
    amax, sync, quant, int8_ar, dequant = rewritten
    assert amax.local_shape == (16, 128) and amax.padded_shape == (16, 128) and amax.dtype == "fp32"
    assert amax.notes == ()
    assert sync.local_shape == (128,) and sync.padded_shape == (128,) and sync.sharding.reduce_op == Slot.of("max")
    assert sync.notes == ()
    assert quant.family == "quantize" and quant.dtype == "int8"
    assert (quant.local_shape, quant.padded_shape, quant.launch_shape) == ((16, 128), (16, 128), (16, 128))
    assert quant.notes == ()
    assert quant.semantics.present and isinstance(quant.semantics.value, VectorSemantics)
    assert (quant.vector_ops, quant.mte2_bytes, quant.mte3_bytes) == (
        float(2 * 16 * 128), float(16 * 128 * 2 + 128 * 4), float(16 * 128),
    )
    assert int8_ar.dtype == "int8" and int8_ar.link_bytes == pytest.approx(ar.link_bytes * 0.5)
    assert dequant.dtype == "bf16"
    assert (dequant.local_shape, dequant.padded_shape, dequant.launch_shape) == ((16, 128), (16, 128), (16, 128))
    assert dequant.notes == ()
    assert dequant.semantics.present and isinstance(dequant.semantics.value, VectorSemantics)
    assert (dequant.vector_ops, dequant.mte2_bytes, dequant.mte3_bytes) == (
        float(2 * 16 * 128), float(16 * 128 + 128 * 4), float(16 * 128 * 2),
    )

    sharded_ar = replace(ar, semantic_shape=(16, 512))
    sharded_dequant = rewrite_quantized_allreduce(
        (sharded_ar,), runtime, "bf16", machine=a2_machine, feature_plan=_feature_plan(qar_dtype="int8", min_numel=1),
    )[-1]
    assert sharded_dequant.semantic_shape == (16, 512)
    assert sharded_dequant.local_shape == (16, 128)

    unchanged_arch = rewrite_quantized_allreduce(
        (ar,), runtime, "bf16", machine=a3_machine, feature_plan=_feature_plan(qar_dtype="int8", min_numel=1),
    )
    assert unchanged_arch == [ar]

    unchanged_plan = rewrite_quantized_allreduce(
        (ar,), runtime, "bf16", machine=a2_machine, feature_plan=_feature_plan(qar_dtype="none", min_numel=0),
    )
    assert unchanged_plan == [ar]

    legacy_runtime = replace(
        runtime,
        metadata=(("arch_family", "A2"), ("quantized_all_reduce_config", {"enable": True, "min_numel": 1})),
    )
    legacy_rewritten = rewrite_quantized_allreduce((ar,), legacy_runtime, "bf16")
    assert [op.op_id for op in legacy_rewritten] == [op.op_id for op in rewritten]


@pytest.mark.parametrize(("model", "sku", "layers", "tp", "ep", "dcp", "pcp", "request_spec"), [
    ("kimi-k3.1", _A3, 4, 2, 2, 2, 1, StepRequest("decode", 4, 512, 4, scope="model", admission_mode=_PROBE)),
    ("deepseek-v3.2", _A3, 2, 2, 1, 2, 1, StepRequest("decode", 4, 512, 4, scope="model", admission_mode=_PROBE)),
    ("qwen3-32b", _A3, 1, 2, 1, 1, 2, StepRequest("prefill", 64, 0, 1, scope="model", admission_mode=_PROBE)),
])
def test_live_cp_models_compile_and_conserve_work(
    model: str, sku: str, layers: int, tp: int, ep: int, dcp: int, pcp: int, request_spec: StepRequest,
) -> None:
    case = compose_case(model, sku, options={
        "admission_mode": _PROBE, "layers": layers, "tp": tp, "ep": ep, "dcp": dcp, "pcp": pcp, "quant": "bf16",
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(request_spec)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert spine.evaluate(plan, request_spec.scope).summary.step_span_ns > 0


def test_ag025_migrated_files_clean_and_honest_retentions_exact() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    shapes, opspecs = _scan_ag025(repo_root)
    shape_counts = Counter(item.path.as_posix() for item in shapes)
    op_counts = Counter(item.path.as_posix() for item in opspecs)
    prefix = "mindie_agent/sim/prediction/frontend"
    assert (shape_counts[f"{prefix}/collective_builders.py"], op_counts[f"{prefix}/collective_builders.py"]) == (0, 0)
    assert (shape_counts[f"{prefix}/context_parallel_geometry.py"], op_counts[f"{prefix}/context_parallel_geometry.py"]) == (9, 1)
    assert (shape_counts[f"{prefix}/context_parallel_ops.py"], op_counts[f"{prefix}/context_parallel_ops.py"]) == (18, 4)
    assert (shape_counts[f"{prefix}/context_parallel_attention.py"], op_counts[f"{prefix}/context_parallel_attention.py"]) == (9, 1)
