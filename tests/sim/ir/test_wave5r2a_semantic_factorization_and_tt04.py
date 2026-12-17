# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator semantic factorization and the typed TT04 contract surface."""

from dataclasses import FrozenInstanceError, fields, replace
from math import isfinite
from random import Random
from typing import get_args, get_type_hints

import pytest
from _support.clean_step import compile_clean_compiled_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import evaluate_physical_plan
from mindie_agent.sim.ir import logical_graph, op_semantics
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, canonical_sha256
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    PhysicalCaptureDeclaration,
    StructureOpSemantics,
    WeightQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_semantics import (
    OP_SEMANTICS_FAMILY_TAGS,
    ActivationScalarSpec,
    AttentionSemantics,
    AuxiliaryModelSemantics,
    CollectiveSemantics,
    EmbeddingSemantics,
    ExpertLogitWeightLaw,
    LinearSemantics,
    MoeRoutingSemantics,
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    QuantPlaneSpec,
    RecurrentSemantics,
    ReductionOrderKind,
    ReductionTreeSpec,
    RotaryPositionalSemantics,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    SpeculationSamplingSemantics,
    TopkScoreSelector,
    TransferOffloadSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import OneHopDirectDma
from mindie_agent.sim.schema import operators
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.structure_native import StructureOperator

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

REDUCTION = ReductionTreeSpec(
    (-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
    RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
)
PLANE = QuantPlaneSpec("unquantized", DTypeCode.BF16)
ATTENTION = AttentionSemantics(
    variant="mha_gqa", q_heads_local=4, kv_heads_local=2, qk_nope_dim=64,
    qk_rope_dim=0, v_head_dim=64, kv_lora_rank=EMPTY_SLOT, softmax_scale=0.125,
    score_reduction=REDUCTION, mask_kind="causal", sliding_window=EMPTY_SLOT,
    has_attention_sinks=False, position_convention="contiguous_offset",
    k_cache_plane=PLANE, v_cache_plane=PLANE, kv_owner_layer_id=0, cp_semantics=EMPTY_SLOT,
)
NORM = NormPointwiseSemantics(
    op_kind="rmsnorm", eps=Slot.of(1e-5), gamma_offset=0.0, has_weight=True,
    has_norm_bias=False, residual_order="none", gated_norm_order="none",
    variance_reduction=Slot.of(REDUCTION), activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
)
MOE = MoeRoutingSemantics("gate_select", 8, 8, tuple(range(8)), TopkScoreSelector(), ExpertLogitWeightLaw())
TRANSFER = TransferOffloadSemantics()

FAMILIES: tuple[tuple[OpAlgebraicSemantics, OpAlgebraicSemantics], ...] = (
    (LinearSemantics(), LinearSemantics(transpose_b=False)),
    (ATTENTION, replace(ATTENTION, mask_kind="none")),
    (
        SparseIndexerSemantics("lightning_fp16", 4, 64, 16, 4, 0, REDUCTION),
        SparseIndexerSemantics("lightning_fp16", 4, 64, 8, 4, 0, REDUCTION),
    ),
    (
        RotaryPositionalSemantics("neox_1d", 64, (64,), "cached_cos_sin_index"),
        RotaryPositionalSemantics("interleaved_1d", 64, (64,), "cached_cos_sin_index"),
    ),
    (NORM, replace(NORM, gamma_offset=1.0)),
    (
        RecurrentSemantics("gdn_chunk_delta", 4, 4, 4, 64, 64, EMPTY_SLOT, False, EMPTY_SLOT, EMPTY_SLOT),
        RecurrentSemantics("gdn_chunk_delta", 4, 4, 4, 64, 64, EMPTY_SLOT, True, EMPTY_SLOT, EMPTY_SLOT),
    ),
    (MOE, replace(MOE, weight_law=ExpertLogitWeightLaw(denom_mode="sum_plus_eps"))),
    (
        SpeculationSamplingSemantics("target_verify", False, "target_greedy", 4),
        SpeculationSamplingSemantics("target_verify", True, "target_greedy", 4),
    ),
    (EmbeddingSemantics(0, 256, 32), EmbeddingSemantics(0, 256, 64)),
    (AuxiliaryModelSemantics("vit_patch_conv", (8, 8)), AuxiliaryModelSemantics("vit_patch_conv", (16, 8))),
    (
        CollectiveSemantics("allreduce", "tp", (0, 1), Slot.of(REDUCTION)),
        CollectiveSemantics("allreduce", "tp", (1, 0), Slot.of(REDUCTION)),
    ),
    (TRANSFER, replace(TRANSFER, physical_refinement=Slot.of(OneHopDirectDma()))),
    (VectorSemantics((), (), (), independent_rows=0), VectorSemantics((), (), (), independent_rows=4)),
)


def example_op() -> LogicalOpNode:
    tensor = TensorSpec("x", (1, 64), DTypeCode.BF16, 128)
    return LogicalOpNode(
        op_id="decode.layer0", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(tensor,), logical_outputs=(tensor,),
        data_deps=(), control_deps=(), quant_role="gemm", requests=("request-7",),
    )


def test_all_algebraic_semantics_families_are_exercised() -> None:
    assert len(FAMILIES) == len(get_args(OpAlgebraicSemantics)) == 13
    assert {type(value) for value, _ in FAMILIES} == set(get_args(OpAlgebraicSemantics))
    assert {value.family_tag for value, _ in FAMILIES} == OP_SEMANTICS_FAMILY_TAGS
    base = example_op()
    assert len({canonical_sha256(replace(base, semantics=Slot.of(value)).semantic_projection()) for value, _ in FAMILIES}) == 13


@pytest.mark.parametrize(("value", "changed"), FAMILIES, ids=[value.family_tag for value, _ in FAMILIES])
def test_semantics_family_rejects_bag_and_commits_causal_fields(
    value: OpAlgebraicSemantics, changed: OpAlgebraicSemantics,
) -> None:
    assert type(value) is type(changed)
    assert get_args(get_type_hints(type(value))["family_tag"]) == (value.family_tag,)
    base = example_op()
    op = replace(base, semantics=Slot.of(value))
    assert op.semantics.value is value
    assert canonical_sha256(op.semantic_projection()) != canonical_sha256(base.semantic_projection())
    assert canonical_sha256(op.semantic_projection()) != canonical_sha256(
        replace(base, semantics=Slot.of(changed)).semantic_projection()
    )

    deleted_bag = "metadata"
    pytest.raises(TypeError, replace, value, **{deleted_bag: {"family_tag": "untyped"}}).match(deleted_bag)
    pytest.raises(FrozenInstanceError, setattr, value, "family_tag", "untyped").match("family_tag")


@pytest.mark.parametrize("value", [value for value, _ in FAMILIES], ids=[value.family_tag for value, _ in FAMILIES])
def test_semantic_projection_is_invariant_under_provenance(value: OpAlgebraicSemantics) -> None:
    op = replace(example_op(), semantics=Slot.of(value))
    expected = op.semantic_projection()
    digest = canonical_sha256(expected)
    rng = Random(20261206)
    alphabet = "aλ雪\0\n"
    mutations = [("", ""), ("transpose_b", "False"), ("gamma_offset", "99"), ("denom_mode", "untyped")]
    for _ in range(24):
        label, text = ("".join(rng.choices(alphabet, k=rng.randrange(16))) for _ in range(2))
        mutations.append((label, text))

    evidence = EMPTY_PROVENANCE
    for label, text in mutations:
        evidence = evidence.with_entry(label, text).merged(OpaqueProvenance.from_diagnostic(label, text))
        observed = replace(op, provenance=evidence)
        assert observed.provenance is evidence
        assert observed.semantic_projection() == expected
        assert canonical_sha256(observed.semantic_projection()) == digest
    reordered = OpaqueProvenance.from_pairs(tuple(reversed(mutations)))
    assert replace(op, provenance=reordered).semantic_projection() == expected


def test_reduction_tree_changes_projection_digest() -> None:
    linear = LinearSemantics(reduction=REDUCTION)
    op = replace(example_op(), semantics=Slot.of(linear))
    changed = replace(REDUCTION, order_kind=ReductionOrderKind.SEQUENTIAL_LEFT)
    assert canonical_sha256(replace(example_op(), semantics=Slot.of(replace(linear, reduction=changed))).semantic_projection()) != (
        canonical_sha256(op.semantic_projection())
    )


def test_moe_and_transfer_reject_inconsistent_executable_contracts() -> None:
    with pytest.raises(ModelingError, match="moe_weight_law_requires_positive_floor"):
        ExpertLogitWeightLaw(denom_mode="max_sum_explicit_floor")
    with pytest.raises(ModelingError, match="transfer_refinement_payload_mismatch"):
        replace(TRANSFER, physical_refinement=Slot.of(OneHopDirectDma(payload_bytes=2)))


def test_typed_operator_contracts_replace_deleted_bags() -> None:
    capture = PhysicalCaptureDeclaration(bucket=Slot.of(16))
    weight_quant = WeightQuantContract(weight_only_bits=Slot.of(4))
    attrs = LogicalOpAttributes(top_k=Slot.of(8))
    op = replace(example_op(), capture=Slot.of(capture))
    abi = TensorPrecisionABI("dense", "bf16", weight_quant=weight_quant)
    node = LogicalOpNode("decode.layer0", "gemm", 0, "decode", (), (), (), (), "dense", logical_attrs=attrs)
    structure = StructureOperator.from_wire({"op_semantics": {"epsilon": 1e-5}})

    assert op.capture.value is capture
    assert abi.weight_quant is weight_quant
    assert node.logical_attrs is attrs
    assert structure.op_semantics.epsilon.value == 1e-5
    for instance, name, annotation, deleted in (
        (op, "capture", Slot[PhysicalCaptureDeclaration], "metadata"),
        (abi, "weight_quant", WeightQuantContract, "weight_metadata"),
        (node, "logical_attrs", LogicalOpAttributes, "attrs"),
        (structure, "op_semantics", StructureOpSemantics, "semantic_attrs"),
    ):
        cls = type(instance)
        assert get_type_hints(cls)[name] == annotation
        assert deleted not in {item.name for item in fields(cls)}
        assert deleted not in dir(instance)
        pytest.raises(TypeError, replace, instance, **{deleted: {}}).match(deleted)


def test_deleted_bag_symbols_are_absent() -> None:
    for module in (operators, logical_graph, op_semantics):
        for name in ("OperatorField", "OperatorFields", "OperatorDeclaration", "LogicalAttrValue"):
            assert name not in dir(module)


def _assert_lowered_algebra(node: LogicalOpNode, algebra: OpAlgebraicSemantics) -> None:
    """Match source facts to the algebra resolved during lowering, without parsing op IDs."""
    attrs, execution = node.logical_attrs, node.execution
    if isinstance(algebra, EmbeddingSemantics):
        assert algebra.vocab_end_index - algebra.vocab_start_index == attrs.vocab_size.value > 0
        assert node.logical_inputs[0].shape == (attrs.num_tokens.value,)
        assert node.logical_inputs[0].dtype == DTypeCode.INT64
        assert node.logical_outputs[0].shape[-1] == attrs.hidden_size.value
    elif isinstance(algebra, AttentionSemantics):
        attention = execution.attention
        assert (algebra.q_heads_local, algebra.kv_heads_local) == (attention.heads.value, attention.kv_heads.value)
        assert algebra.kv_lora_rank == attention.kv_lora_rank
        assert algebra.qk_rope_dim == attention.rotary_dim.value
    elif isinstance(algebra, MoeRoutingSemantics):
        route = execution.kernels.value.routing.value
        assert algebra.num_logical_experts == route.num_experts
        assert algebra.id_selector.top_k == route.top_k
    elif isinstance(algebra, RecurrentSemantics):
        gdn = execution.kernels.value.recurrent.value.gdn.value
        assert (algebra.head_k_dim, algebra.head_v_dim) == (gdn.dk, gdn.dv)
        assert (algebra.k_heads_local, algebra.v_heads_local) == (gdn.hk, gdn.hv)
    elif isinstance(algebra, CollectiveSemantics):
        assert len(algebra.ordered_group_ranks) == attrs.world_size.value == node.sharding.comm_group_size.value
    elif isinstance(algebra, SpeculationSamplingSemantics):
        assert node.semantics.value == algebra
    else:
        pytest.fail(f"Unexpected family algebra for {node.semantic_kind}: {type(algebra).__name__}")


@pytest.mark.parametrize(("model", "sku", "phase", "tp", "proposals", "family"), [
    ("qwen3-8b", "a2", "decode", 2, 0, AttentionSemantics),
    ("deepseek-v3", "a3", "decode", 1, 0, AttentionSemantics),
    ("qwen3-30b-a3b", "a5", "decode", 1, 0, MoeRoutingSemantics),
    ("qwen3.5-27b", "a5", "prefill", 1, 0, RecurrentSemantics),
    ("qwen3.5-35b-a3b", "a5", "decode", 1, 1, SpeculationSamplingSemantics),
])
def test_evaluated_plans_carry_family_specific_algebra(model, sku, phase, tp, proposals, family) -> None:
    options = {
        "deployment": "colocated", "layers": 1, "tp": tp, "dp": 1, "ep": 1, "quant": "bf16",
        "prompt_tokens": 32, "output_tokens": 4, "concurrency": 1, "mtp_proposal_tokens": proposals,
    }
    if proposals:
        options.update(spec_method="mtp", mtp_acceptance_length=1.5)
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    request = StepRequest(
        phase, admission_mode=_PROBE, tokens=32 if phase == "prefill" else 1 + proposals,
        context=0 if phase == "prefill" else 32, scope="model",
    )
    compiled = compile_clean_compiled_step(case, request)
    graph, plan = compiled.verified_program.graph, compiled.physical_plan
    receipt = evaluate_physical_plan(plan)
    assert isfinite(receipt.summary.step_span_us) and receipt.summary.step_span_us > 0

    # SSA carries family-specific facts either in the algebra or in typed
    # execution declarations. The physical program must realize both.
    source_families = {"embedding", "gqa", "mla", "moe_gating_topk", "gdn", "acceptance", "allreduce"}
    expected = {LinearSemantics, NormPointwiseSemantics, EmbeddingSemantics, family}
    if tp > 1:
        expected.add(CollectiveSemantics)
    for rank, nodes in graph.nodes_by_rank:
        by_id = {node.op_id: node for node in nodes}
        logical = [node.semantics.value for node in nodes if node.semantics.present]
        assert {LinearSemantics, NormPointwiseSemantics} <= {type(value) for value in logical}
        assert any(isinstance(value, LinearSemantics) and value.weight_quant.storage_dtype == DTypeCode.BF16
                   for value in logical)
        kernels = dict(plan.kernels_by_rank)[rank]
        matched = set()
        for kernel in kernels:
            if kernel.family in source_families:
                source, = kernel.source_logical_ids
                _assert_lowered_algebra(by_id[source], kernel.semantics.value)
                matched.add(type(kernel.semantics.value))
        assert expected - {LinearSemantics, NormPointwiseSemantics} <= matched
        semantics = [op.semantics.value for op in kernels if op.semantics.present]
        assert expected <= {type(value) for value in semantics}
        assert any(isinstance(value, LinearSemantics) and value.weight_quant.storage_dtype == DTypeCode.BF16
                   for value in semantics)
        assert any(isinstance(value, EmbeddingSemantics) and value.vocab_end_index > 0 for value in semantics)
        if model == "deepseek-v3":
            assert any(isinstance(value, AttentionSemantics) and value.kv_lora_rank.present for value in semantics)
        if family is RecurrentSemantics:
            assert any(isinstance(value, RecurrentSemantics) and value.mechanism == "gdn_chunk_delta"
                       and value.head_k_dim > 0 for value in semantics)
        proposal_counts = {
            value.num_speculative_tokens for value in semantics if isinstance(value, SpeculationSamplingSemantics)
        }
        assert proposal_counts == ({proposals} if proposals else set())
        if tp > 1:
            assert any(isinstance(value, CollectiveSemantics) and value.comm_domain == "tp"
                       and len(value.ordered_group_ranks) == tp for value in semantics)
