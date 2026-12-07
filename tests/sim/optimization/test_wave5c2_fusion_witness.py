# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Positive and adversarial cases for the Wave 5C2 fusion certificate."""
from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import SuperKernelAdmissionEvidence
from mindie_agent.sim.backends.abi_registry import (
    default_abi_registry,
    register_abi_snapshot,
    replace_abi_snapshot,
    unregister_abi_snapshot,
)
from mindie_agent.sim.ir.bindings import ValidatedDomainId
from mindie_agent.sim.ir.logical_graph import ElimWitness, SuperKernelRegionSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.optimization.abi_attribution import resolve_hardware_abi_arch
from mindie_agent.sim.optimization.fusion_witness import (
    FusionCheckpoint,
    FusionDeliveryKey,
    FusionEquivalenceWitness,
    FusionGraph,
    FusionGuard,
    FusionObserver,
    FusionOrderEdge,
    FusionPortEdge,
    FusionResidence,
    FusionTerm,
    FusionTransaction,
    FusionValue,
    FusionWork,
    FusionWrite,
    ValidAliasWitness,
    ValidFoldWitness,
    verify_fusion_equivalence,
)
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware

pytestmark = pytest.mark.tier0

_A = (0, "producer")
_B = (0, "consumer")
_C = (0, "outside")
_D = (0, "other")
_Q = (0, "quotient")
_WORK = FusionWork(dcci=1, exposed_launches=1)
_SYMBOL = "sk_demo"


def _edge(src=_A, dst=_B, port=0, version=1):
    return FusionPortEdge(src, dst, port, version, port)


def _write(port, source):
    return FusionWrite(port, FusionValue(terms=(FusionTerm(source),)))


def _constant(port, literal):
    return FusionWrite(port, FusionValue(literal))


def _proof(graph, members=(_A, _B), *, body=None, order=None, **changes):
    return FusionEquivalenceWitness(
        region=SuperKernelRegionSpec("certificate", members, "compiler-r1", _SYMBOL),
        checkpoints=tuple(step for step in graph.body if step.site in members) if body is None else body,
        quotient_order=(_Q,) if order is None else order,
        quotient_site=_Q,
        crossing_ports=tuple(edge for edge in graph.edges if (edge.producer in members) != (edge.consumer in members)),
        work=_WORK,
        **changes,
    )


def _fold_case():
    original_a = FusionCheckpoint(_A, (_constant(0, 7),))
    original_b = FusionCheckpoint(_B, (_write(2, 0),))
    graph = FusionGraph((original_a, original_b), (_edge(),), exports=(2,))
    actual_b = replace(original_b, writes=(_constant(2, 7),))
    fold = ValidFoldWitness(_B, 2, 0, _A, 1, 7)
    return graph, _proof(graph, body=(original_a, actual_b), operand_witnesses=(fold,))


def _alias_case(real_version=None):
    original_a = FusionCheckpoint(_A, (_write(0, 4), _write(1, 4)))
    original_b = FusionCheckpoint(_B, (_write(2, 0),))
    real = () if real_version is None else (_edge(port=1, version=real_version),)
    graph = FusionGraph((original_a, original_b), (_edge(), *real), exports=(2,))
    actual_b = replace(original_b, writes=(_write(2, 1),))
    alias = ValidAliasWitness(_B, 2, 0, _A, 1, 1, _A, real_version)
    return graph, _proof(graph, body=(original_a, actual_b), operand_witnesses=(alias,))


def test_empty_region_contract_rejected():
    with pytest.raises(ModelingError, match="superkernel_requires_distinct_members"):
        SuperKernelRegionSpec("empty", (), "compiler-r1", _SYMBOL)


def test_witnessed_fold_exact_across_all_initial_states():
    graph, witness = _fold_case()
    assert verify_fusion_equivalence(graph, witness) == _WORK


def test_exact_fold_can_omit_a_redundant_physical_write():
    graph, witness = _fold_case()
    a, b = graph.body
    a = replace(a, writes=(*a.writes, _constant(2, 7)))
    graph = replace(graph, body=(a, b))
    witness = replace(witness, checkpoints=(a, replace(b, writes=())))
    assert verify_fusion_equivalence(graph, witness) == _WORK


@pytest.mark.parametrize("version", (None, 3))
def test_witnessed_alias_matches_optional_live_real_port_version(version):
    graph, witness = _alias_case(version)
    assert verify_fusion_equivalence(graph, witness) == _WORK


def test_reaching_alias_accepts_latest_overwrite_and_restore():
    graph, witness = _alias_case()
    producer, consumer = graph.body
    original = replace(producer, site=_C)
    overwrite = FusionCheckpoint(_D, (_constant(0, 1), _constant(1, 1)))
    graph = replace(graph, body=(original, overwrite, producer, consumer))
    witness = replace(witness, quotient_order=(_C, _D, _Q))
    assert verify_fusion_equivalence(graph, witness) == _WORK


@pytest.mark.parametrize("make_case", (_fold_case, _alias_case))
def test_rejects_unwitnessed_operand_changes_even_when_values_are_equal(make_case):
    graph, witness = make_case()
    with pytest.raises(ModelingError, match="fusion_checkpoint_operand_identity"):
        verify_fusion_equivalence(graph, replace(witness, operand_witnesses=()))


@pytest.mark.parametrize("make_case", (_fold_case, _alias_case))
def test_witness_requires_live_original_edge(make_case):
    graph, witness = make_case()
    order_edge = FusionOrderEdge(_A, _B, "effect", "ordered")
    with pytest.raises(ModelingError, match="fusion_original_operand_witness_invalid"):
        verify_fusion_equivalence(replace(graph, edges=(), order_edges=(order_edge,)), witness)


@pytest.mark.parametrize("real_version", (None, 2))
def test_alias_rejects_wrong_live_real_port_version(real_version):
    graph, witness = _alias_case(3)
    alias, = witness.operand_witnesses
    with pytest.raises(ModelingError, match="fusion_alias_witness_invalid"):
        verify_fusion_equivalence(graph, replace(witness, operand_witnesses=(replace(alias, real_version=real_version),)))


def test_alias_rejects_invented_live_real_port_version():
    graph, witness = _alias_case()
    alias, = witness.operand_witnesses
    with pytest.raises(ModelingError, match="fusion_alias_witness_invalid"):
        verify_fusion_equivalence(graph, replace(witness, operand_witnesses=(replace(alias, real_version=1),)))


def test_rejects_stale_producer_across_equal_value_restore():
    graph, witness = _alias_case()
    a, b = graph.body
    overwrite = FusionCheckpoint(_C, (_constant(1, 0),))
    restore = FusionCheckpoint(_D, (_write(1, 4),))
    graph = replace(graph, body=(a, overwrite, restore, b), order_edges=(
        FusionOrderEdge(_A, _C, "effect", "write"),
        FusionOrderEdge(_C, _D, "effect", "overwrite"),
        FusionOrderEdge(_D, _B, "effect", "restore"),
    ))
    witness = _proof(
        graph, (_A, _C, _D, _B), body=(a, overwrite, restore, witness.checkpoints[1]),
        operand_witnesses=witness.operand_witnesses,
    )
    with pytest.raises(ModelingError, match="fusion_alias_witness_invalid"):
        verify_fusion_equivalence(graph, witness)


def test_wrong_fold_literal_rejected_with_positive_budget():
    graph, witness = _fold_case()
    a, b = witness.checkpoints
    with pytest.raises(ModelingError, match="fusion_checkpoint_fidelity"):
        verify_fusion_equivalence(graph, replace(
            witness, precision_budget=10, checkpoints=(a, replace(b, writes=(_constant(2, 8),))),
        ))


@pytest.mark.parametrize("budget", (0, 100))
def test_wrong_operand_rejected_before_numerical_budget(budget):
    graph, witness = _alias_case()
    with pytest.raises(ModelingError, match="fusion_checkpoint_operand_identity"):
        verify_fusion_equivalence(graph, replace(witness, precision_budget=budget, operand_witnesses=()))


def test_swapped_live_operands_rejected_per_output():
    a = FusionCheckpoint(_A, (_constant(0, 7), _constant(1, 7)))
    b = FusionCheckpoint(_B, (_write(2, 0), _write(3, 1)))
    graph = FusionGraph((a, b), (_edge(), _edge(port=1)), exports=(2, 3))
    witness = _proof(graph, body=(a, replace(b, writes=(_write(2, 1), _write(3, 0)))), precision_budget=10)
    with pytest.raises(ModelingError, match="fusion_checkpoint_operand_identity"):
        verify_fusion_equivalence(graph, witness)


def test_direct_read_output_within_declared_precision_budget():
    graph, _ = _fold_case()
    a, b = graph.body
    changed = FusionWrite(2, FusionValue(1, (FusionTerm(0),)))
    witness = _proof(graph, body=(a, replace(b, writes=(changed,))), precision_budget=1)
    assert verify_fusion_equivalence(graph, witness) == _WORK
    with pytest.raises(ModelingError, match="fusion_checkpoint_fidelity"):
        verify_fusion_equivalence(graph, replace(witness, precision_budget=0))


def test_nonconvex_region_detects_paths_through_effects_and_synchronization():
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_write(2, 0),))
    c = FusionCheckpoint(_C)
    graph = FusionGraph(
        (a, c, b), (_edge(),),
        (FusionOrderEdge(_A, _C, "effect", "publish"), FusionOrderEdge(_C, _B, "synchronization", "wait")),
    )
    with pytest.raises(ModelingError, match="fusion_region_nonconvex"):
        verify_fusion_equivalence(graph, _proof(graph, order=(_Q, _C)))


def test_disconnected_region_rejected():
    graph, _ = _fold_case()
    disconnected = replace(graph, edges=())
    with pytest.raises(ModelingError, match="fusion_region_disconnected"):
        verify_fusion_equivalence(disconnected, _proof(disconnected))


def test_reversed_retained_dependency_rejected():
    graph, witness = _fold_case()
    with pytest.raises(ModelingError, match="fusion_retained_dependency_reversed"):
        verify_fusion_equivalence(graph, replace(witness, checkpoints=tuple(reversed(witness.checkpoints))))


def test_independent_reorder_and_checked_discharge():
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_constant(1, 8),))
    c = FusionCheckpoint(_C, (_write(2, 0), _write(3, 1)))
    discharged = _edge()
    graph = FusionGraph((a, b, c), (discharged, _edge(_A, _C), _edge(_B, _C, 1)), exports=(2, 3))
    witness = _proof(graph, (_A, _B, _C), body=(b, a, c), discharged_edges=(discharged,))
    assert verify_fusion_equivalence(graph, witness) == _WORK


def test_independent_reorder_cannot_reorder_observers():
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_constant(1, 8),))
    c = FusionCheckpoint(_C, (_write(2, 0), _write(3, 1)))
    graph = FusionGraph(
        (a, b, c), (_edge(_A, _C), _edge(_B, _C, 1)),
        observers=(FusionObserver(_A, 0), FusionObserver(_B, 1)),
    )
    witness = _proof(graph, (_A, _B, _C), body=(b, a, c))
    with pytest.raises(ModelingError, match="fusion_observer_or_effect_trace_mismatch"):
        verify_fusion_equivalence(graph, witness)


@pytest.mark.parametrize("hazard", ("raw", "war", "waw"))
def test_bernstein_blocks_inversions_even_for_unpublished_ports(hazard):
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_constant(1, 8),))
    if hazard == "raw":
        b = replace(b, writes=(_write(1, 0),))
    elif hazard == "war":
        a = replace(a, writes=(_write(0, 1),))
    else:
        b = replace(b, writes=(_constant(0, 7),))
    c = FusionCheckpoint(_C)
    graph = FusionGraph((a, b, c), (_edge(_A, _C),), (FusionOrderEdge(_A, _C, "effect", "done"),))
    witness = _proof(graph, (_A, _C), body=(a, c), order=(_B, _Q), precision_budget=100)
    with pytest.raises(ModelingError, match="fusion_bernstein_inversion"):
        verify_fusion_equivalence(graph, witness)


def test_bernstein_checks_realized_footprints_when_original_pair_is_independent():
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_constant(1, 7),))
    c = FusionCheckpoint(_C, (_write(2, 1),))
    graph = FusionGraph((a, b, c), (_edge(_B, _C, 1),))
    witness = _proof(
        graph, (_B, _C), body=(b, replace(c, writes=(_write(2, 0),))),
        order=(_Q, _A), operand_witnesses=(ValidAliasWitness(_C, 2, 1, _B, 1, 0, _A, None),),
    )
    with pytest.raises(ModelingError, match="fusion_bernstein_inversion"):
        verify_fusion_equivalence(graph, witness)


def test_guarded_self_read_is_in_the_write_and_read_footprints():
    guard = FusionGuard(1, FusionValue(terms=(FusionTerm(0),)), FusionValue())
    a = FusionCheckpoint(_A, (FusionWrite(0, guard),))
    c = FusionCheckpoint(_C, (_write(2, 0),))
    graph = FusionGraph((a, c), (_edge(_A, _C),), exports=(2,))
    assert verify_fusion_equivalence(graph, _proof(graph, (_A, _C))) == _WORK

    # Moving the guard across either of its input definitions changes the read.
    for overwritten in (0, 1):
        b = FusionCheckpoint(_B, (_constant(overwritten, 1),))
        variant = replace(graph, body=(a, b, c))
        with pytest.raises(ModelingError, match="fusion_bernstein_inversion"):
            verify_fusion_equivalence(variant, _proof(variant, (_A, _C), order=(_B, _Q)))


def test_checkpoint_cannot_supply_an_opaque_or_unbounded_read_function():
    graph, witness = _fold_case()
    a, b = witness.checkpoints
    opaque = FusionWrite(2, lambda state: state[2])  # Runtime rejection at the witness boundary.
    with pytest.raises(ModelingError, match="fusion_invalid_finite_expression"):
        verify_fusion_equivalence(graph, replace(witness, checkpoints=(a, replace(b, writes=(opaque,)))))


def test_out_of_footprint_write_rejected():
    graph, witness = _fold_case()
    a, b = witness.checkpoints
    with pytest.raises(ModelingError, match="fusion_checkpoint_write_footprint"):
        verify_fusion_equivalence(graph, replace(witness, checkpoints=(replace(a, writes=(*a.writes, _constant(9, 0))), b)))


def test_retained_external_edge_detects_clobber_even_if_overwrite_restores_equal_value():
    graph, witness = _fold_case()
    c = FusionCheckpoint(_C, (_constant(5, 7),))
    d = FusionCheckpoint(_D, (_write(6, 5),))
    graph = replace(graph, body=(c, *graph.body, d), edges=(*graph.edges, _edge(_C, _D, 5)))
    witness = replace(witness, quotient_order=(_C, _Q, _D))
    assert verify_fusion_equivalence(graph, witness) == _WORK
    graph = replace(graph, body=(c, replace(graph.body[1], writes=(*graph.body[1].writes, _constant(5, 7))),
                                 *graph.body[2:]))
    witness = replace(witness, checkpoints=(graph.body[1], witness.checkpoints[1]))
    with pytest.raises(ModelingError, match="fusion_edge_operand_mismatch"):
        verify_fusion_equivalence(graph, witness)


def test_crossing_publication_compares_value_at_quotient_exit():
    a = FusionCheckpoint(_A, (_constant(0, 7),))
    b = FusionCheckpoint(_B, (_constant(0, 8),))
    c = FusionCheckpoint(_C)
    graph = FusionGraph((a, b, c), (_edge(_A, _C),), (FusionOrderEdge(_A, _B, "effect", "ordered"),))
    with pytest.raises(ModelingError, match="fusion_edge_operand_mismatch"):
        verify_fusion_equivalence(graph, _proof(graph, order=(_Q, _C)))


def test_observed_intermediate_glitch_does_not_vanish_with_equal_final_value():
    a = FusionCheckpoint(_A, (_constant(0, 0),))
    b = FusionCheckpoint(_B, (_constant(0, 0),))
    graph = FusionGraph(
        (a, b), order_edges=(FusionOrderEdge(_A, _B, "effect", "observe"),),
        observers=(FusionObserver(_A, 0), FusionObserver(_B, 0)), exports=(0,),
    )
    witness = _proof(graph, body=(replace(a, writes=(_constant(0, 1),)), b))
    with pytest.raises(ModelingError, match="fusion_checkpoint_fidelity"):
        verify_fusion_equivalence(graph, witness)


@pytest.mark.parametrize("changed", (("publish", "signal"), ("signal",)))
def test_effects_preserve_identity_order_and_interleaving(changed):
    graph, _ = _fold_case()
    a, b = graph.body
    a = replace(a, effects=("signal", "publish"))
    graph = replace(graph, body=(a, b), observers=(FusionObserver(_B, 2),))
    with pytest.raises(ModelingError, match="fusion_observer_or_effect_trace_mismatch"):
        verify_fusion_equivalence(graph, _proof(graph, body=(replace(a, effects=changed), b)))


def _memory_case():
    graph, witness = _fold_case()
    key = FusionDeliveryKey(_A, (_B,), 0, 1, ValidatedDomainId("ub"))
    eliminated = FusionTransaction("41", key, "write", 16, 1, 2)
    survivor = replace(eliminated, transaction_id="42", bytes=8)
    spill = replace(eliminated, transaction_id="43", kind="spill", bytes=4)
    grant = ElimWitness("41", "buffer", 1, 2, 16, 16, 1, Slot.of(_A), (_B,), Slot.of(key.coherence_domain))
    residence = FusionResidence("buffer", key, 0, 3, 16)
    return replace(graph, transactions=(eliminated, survivor)), replace(
        witness, region=replace(witness.region, eliminations=(grant,)),
        transactions=(survivor, spill), added_transactions=(spill,), residences=(residence,),
        work=replace(_WORK, spill_bytes=4, write_bytes=8),
    )


def test_exact_elimination_and_physical_work_billing():
    graph, witness = _memory_case()
    assert verify_fusion_equivalence(graph, witness) == witness.work


def test_missing_elimination_witness_41_is_rejected():
    graph, witness = _memory_case()
    with pytest.raises(ModelingError, match="fusion_transaction_conservation"):
        verify_fusion_equivalence(graph, replace(witness, region=replace(witness.region, eliminations=())))


@pytest.mark.parametrize("mutation", ("capacity", "delivery", "lifetime"))
def test_elimination_witness_requires_physical_capacity_delivery_and_lifetime(mutation):
    graph, witness = _memory_case()
    residence, = witness.residences
    if mutation == "capacity":
        residence = replace(residence, capacity_bytes=32)
    elif mutation == "delivery":
        residence = replace(residence, key=replace(residence.key, version=2))
    else:
        residence = replace(residence, life_hi=1)
    with pytest.raises(ModelingError, match="fusion_elimination_witness_invalid:41"):
        verify_fusion_equivalence(graph, replace(witness, residences=(residence,)))


def test_rejects_simultaneous_residence_overcommit():
    graph, witness = _memory_case()
    first, survivor = graph.transactions
    proof, = witness.region.eliminations
    second = replace(first, transaction_id="44")
    graph = replace(graph, transactions=(first, second, survivor))
    region = replace(witness.region, eliminations=(proof, replace(proof, transaction_id="44")))
    with pytest.raises(ModelingError, match="fusion_residence_overcommitted"):
        verify_fusion_equivalence(graph, replace(witness, region=region))


@pytest.mark.parametrize("charge", ("spill_bytes", "write_bytes", "dcci", "exposed_launches"))
def test_omitted_work_rejected(charge):
    graph, witness = _memory_case()
    with pytest.raises(ModelingError, match="fusion_work_billing_mismatch"):
        verify_fusion_equivalence(graph, replace(witness, work=replace(witness.work, **{charge: 0})))


def test_barrier_requires_supported_and_charged_identity():
    graph, witness = _fold_case()
    graph = replace(graph, order_edges=(FusionOrderEdge(_A, _B, "synchronization", "release"),))
    with pytest.raises(ModelingError, match="fusion_unsupported_barrier"):
        verify_fusion_equivalence(graph, witness)
    graph = replace(graph, supported_fences=frozenset({"release"}))
    with pytest.raises(ModelingError, match="fusion_work_billing_mismatch"):
        verify_fusion_equivalence(graph, witness)
    paid = replace(_WORK, fences=("release",))
    assert verify_fusion_equivalence(graph, replace(witness, work=paid)) == paid


def test_dcci_off_requires_matching_effective_compiler_receipt():
    graph, witness = _fold_case()
    digest = "e" * 64
    region = replace(witness.region, dcci_after_kernel_end=Slot.of(()), compiler_receipt_sha256=Slot.of(digest))
    witness = replace(witness, region=region, work=replace(_WORK, dcci=0))
    with pytest.raises(ModelingError, match="fusion_dcci_compiler_receipt_mismatch"):
        verify_fusion_equivalence(graph, witness)
    receipt = SuperKernelAdmissionEvidence(region.region_id, _SYMBOL, region.compiler_revision, digest, ())
    assert verify_fusion_equivalence(graph, replace(witness, compiler_receipt=receipt)).dcci == 0
    with pytest.raises(ModelingError, match="fusion_dcci_compiler_receipt_mismatch"):
        verify_fusion_equivalence(graph, replace(witness, compiler_receipt=replace(
            receipt, dcci_after_kernel_end=(".*",),
        )))


def test_abi_attribution_uses_live_fourth_arch_registration_and_replacement():
    arch = "A6-W01"
    base = default_abi_registry().get_snapshot("A2")
    entry = replace(base.entries[0], device_arch=arch)
    catalog = AbiCatalogSnapshot.create(arch, "extension-sku", base.stack_or_cann_version, (entry,), schema_version=base.schema_version)
    updated = AbiCatalogSnapshot.create(arch, "extension-sku-v2", base.stack_or_cann_version, (entry,), schema_version=base.schema_version)
    machine = Hardware("", (), arch_family=arch.lower())
    assert resolve_hardware_abi_arch(machine) == (None, "unknown")
    register_abi_snapshot(catalog)
    try:
        assert resolve_hardware_abi_arch(machine) == (arch, "extension-sku")
        replace_abi_snapshot(updated)
        assert resolve_hardware_abi_arch(machine) == (arch, "extension-sku-v2")
    finally:
        unregister_abi_snapshot(arch)
    assert resolve_hardware_abi_arch(machine) == (None, "unknown")
