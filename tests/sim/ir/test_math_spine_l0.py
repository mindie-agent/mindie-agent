# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract and arithmetic regressions for the L0 math spine."""
from __future__ import annotations

import ast
import math
import sys
from dataclasses import fields, replace
from itertools import permutations
from pathlib import Path
from types import ModuleType

import pytest
from mindie_agent.contracts.stage_e_admission import (
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
)
from mindie_agent.sim.ir import comm_group_algebra
from mindie_agent.sim.ir import subgraph_conservation as ir_sc
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.comm_group_algebra import (
    CANONICAL_RANK_GRID_ORDER,
    RankLatticeSpec,
    map_groups_to_physical,
    validate_fine_grained_tp_groups,
)
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.logical_graph import ParallelTopology
from mindie_agent.sim.ir.op_extended_contracts import RegionAddressRun
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.parallel import GlobalRank, ParallelSpec, local_tp_groups
from mindie_agent.sim.schema.speculative import SpeculativeSpec, compute_speculative_accept_step
from mindie_agent.sim.templates import contracts as templates_contracts

pytestmark = pytest.mark.tier0


def _work() -> ir_sc.SemanticWorkItem:
    return ir_sc.SemanticWorkItem(
        "projection", "matrix_mac", DTypeCode.MXFP4, 128, ("cube", "aiv_simd"),
        ("dataparallel", "streamk"), True, 3, 1, 2,
    )


def _hardware(ranks: tuple[int, ...]) -> Hardware:
    return Hardware(
        "rank inventory",
        tuple(Device(rank, 1024, (("bf16", 1.0),), ()) for rank in ranks),
        ranks_per_node=len(ranks),
    )


def test_semantic_work_is_a_canonical_l0_record() -> None:
    work = _work()
    assert templates_contracts.SemanticWorkItem is ir_sc.SemanticWorkItem
    assert templates_contracts.MatrixEngine is ir_sc.MatrixEngine
    assert templates_contracts.SemanticWorkKind is ir_sc.SemanticWorkKind
    assert work.eligible_engines == ("cube", "aiv_simd")
    assert work.canonical_fields(canonical_json_value) == {
        "work_id": "projection",
        "kind": "matrix_mac",
        "dtype": canonical_json_value(DTypeCode.MXFP4),
        "logical_ops": 128,
        "admitted_engines": {"$tuple": ["cube", "aiv_simd"]},
        "admissible_schedulers": {"$tuple": ["dataparallel", "streamk"]},
        "inline_epilogue_absorbable": True,
        "die": 3,
        "replica": 1,
        "pp_stage": 2,
    }
    assert canonical_sha256(work) == canonical_sha256(_work())
    assert canonical_sha256(work) != canonical_sha256(replace(work, pp_stage=1))
    with pytest.raises(ModelingError, match="template_semantic_work_invalid"):
        replace(work, logical_ops=-1)


@pytest.mark.parametrize("module", [ir_sc, comm_group_algebra])
def test_math_modules_import_only_l0_and_stdlib(module: ModuleType) -> None:
    package = "mindie_agent.sim.ir"
    assert module.__file__ is not None
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert node.level in (0, 1)
            imports = (f"{package}.{node.module}" if node.level else node.module,)
        else:
            continue
        for name in imports:
            assert (
                name.partition(".")[0] in sys.stdlib_module_names
                or name.startswith(("mindie_agent.contracts.", f"{package}."))
            ), name


def test_ledger_and_receipt_commit_to_exhaustive_canonical_fields() -> None:
    work = _work()
    scale = ir_sc.SubgraphScaleDemand("weight", "MXFP4", "global_pre_shard", 2, 4, pack_multiple=2)
    entry = ir_sc.SubgraphDemandEntry(
        1, 2, 3, "projection", "weight", required_aic_flops=128, required_payload_bytes=32,
        required_scale_bytes=4, scale_demands=(scale,), address_runs=(RegionAddressRun(16, 64, 1, 32),),
        precision_transitions=(ir_sc.PrecisionTransition(DTypeCode.BF16, DTypeCode.MXFP4),), semantic_work=(work,),
    )
    ledger = ir_sc.SubgraphDemandLedger.from_entries((entry,))
    stage_scope = CertificationScope("TP1", "decode", "eager", (), 1, (1, 1), (0, 128), (1, 1))
    five_tuple = Slot.of(FiveTupleKey("example", "f" * 64, "MXFP4", "A5", "pin+cann", stage_scope))
    receipt = ir_sc.verify_declared_work_and_scale_conservation(
        ledger, {(1, 2, 3, "projection"): 128}, {}, {(1, 2, 3, "projection"): 4},
        five_tuple=five_tuple,
    )
    receipt_fields = receipt.canonical_fields(canonical_json_value)
    assert receipt_fields["five_tuple"] == canonical_json_value(five_tuple)
    assert receipt_fields["provenance_tier"] == ProvenanceTier.SEALED_SIMULATION.value
    assert receipt.demand_ledger_sha256 == ledger.ledger_sha256
    assert receipt.is_clean and receipt.checked_entries == 1
    assert ledger.entries_for_owner(1, 2, 3) == (entry,)
    assert ledger.demand_for(1, 2, 3, "projection") == (entry,)
    assert ledger.demand_for(0, 2, 3, "projection") == ()
    for record in (entry.owner_key, scale, *entry.precision_transitions, entry, ledger, receipt):
        assert record.canonical_fields(canonical_json_value).keys() == {part.name for part in fields(record)}
    assert ledger.ledger_sha256 == canonical_sha256((entry,))
    assert canonical_sha256(receipt) == canonical_sha256(replace(receipt))
    different_scope = replace(stage_scope, verified_layers=2)
    different_key = Slot.of(replace(five_tuple.value, scope=different_scope))
    assert ir_sc.verify_declared_work_and_scale_conservation(
        ledger, {(1, 2, 3, "projection"): 128}, {}, {(1, 2, 3, "projection"): 4},
        five_tuple=different_key,
    ).receipt_sha256 != receipt.receipt_sha256
    with pytest.raises(ModelingError, match="subgraph_demand_ledger_sha256_mismatch"):
        replace(ledger, entries=())
    with pytest.raises(ModelingError, match="subgraph_conservation_receipt_sha256_mismatch"):
        replace(receipt, checked_entries=2)


def test_conservation_rejects_only_deficient_positive_demands() -> None:
    quantized = ir_sc.SubgraphDemandEntry(0, 0, 0, "projection", "quantized", 128, 12, 32, 4)
    no_scale = ir_sc.SubgraphDemandEntry(0, 0, 0, "bf16", "weight", required_aic_flops=64)
    alias = ir_sc.SubgraphDemandEntry(0, 0, 0, "alias", "view", required_payload_bytes=64)
    zero_kernel = ir_sc.SubgraphDemandEntry(0, 0, 0, "zero_kernel", "view")
    ledger = ir_sc.SubgraphDemandLedger.from_entries((quantized, no_scale, alias, zero_kernel))
    assert quantized.has_positive_work_demand and quantized.has_positive_scale_demand
    assert not no_scale.has_positive_scale_demand and not alias.has_positive_work_demand
    projection_key = (0, 0, 0, "projection")
    aic_supply = {projection_key: 127, (0, 0, 0, "bf16"): 64}
    scale_supply = {projection_key: 0}
    receipt = ir_sc.verify_declared_work_and_scale_conservation(
        ledger, aic_supply, {}, scale_supply,
        enforcement_mode="probe_record_only", provenance_tier=ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    assert not receipt.is_clean and receipt.checked_entries == 4
    assert receipt.provenance_tier is ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    assert {(v.code, v.required_value, v.supplied_value) for v in receipt.violations} == {
        ("aic_flops_deficit", 128, 127), ("aiv_ops_deficit", 12, 0), ("scale_bytes_deficit", 4, 0),
    }
    assert {v.source_id for v in receipt.violations} == {"projection"}
    violation = receipt.violations[0]
    assert violation.canonical_fields(canonical_json_value).keys() == {part.name for part in fields(violation)}
    with pytest.raises(ModelingError, match="subgraph_conservation_violation:aic_flops_deficit"):
        ir_sc.verify_declared_work_and_scale_conservation(ledger, aic_supply, {}, scale_supply)
    aic_supply[projection_key] = 128
    assert ir_sc.verify_declared_work_and_scale_conservation(
        ledger, aic_supply, {projection_key: 12}, {projection_key: 4},
    ).is_clean


def test_independent_roles_cannot_reuse_one_sources_supply() -> None:
    weight = ir_sc.SubgraphDemandEntry(0, 0, 0, "projection", "weight", required_scale_bytes=4)
    activation = replace(weight, semantic_role="activation")
    ledger = ir_sc.SubgraphDemandLedger.from_entries((weight, activation))
    assert ledger.demand_for(0, 0, 0, "projection") == (weight, activation)
    receipt = ir_sc.verify_declared_work_and_scale_conservation(
        ledger, {}, {}, {(0, 0, 0, "projection"): 6}, enforcement_mode="probe_record_only",
    )
    assert len(receipt.violations) == 1
    violation = receipt.violations[0]
    assert (violation.semantic_role, violation.supplied_value, violation.required_value) == ("activation", 2, 4)
    with pytest.raises(ModelingError, match="subgraph_demand_entry_duplicate"):
        ir_sc.SubgraphDemandLedger.from_entries((weight, weight))


def test_canonical_stage_fibers_and_legacy_topology_order() -> None:
    lattice = RankLatticeSpec(tp=2, dp=2, pp=2)
    assert lattice.ordered_fiber(("tp", "dp"), {"pcp": 0, "pp": 0, "external_dp": 0}) == (0, 1, 4, 5)
    assert lattice.ordered_fiber(("tp", "dp"), {"pp": 1}) == (2, 3, 6, 7)
    assert lattice.partition_fibers(("dp", "tp")) == ((0, 1, 4, 5), (2, 3, 6, 7))
    assert lattice.tp_groups() == ((0, 1), (2, 3), (4, 5), (6, 7))
    assert lattice.pp_groups() == ((0, 2), (1, 3), (4, 6), (5, 7))
    assert lattice.dp_groups() == ((0, 4), (1, 5), (2, 6), (3, 7))
    assert lattice.stage_ranks(1, 0) == (4, 5)
    legacy = ParallelTopology(2, 2, 1, 2, False)
    assert legacy.rank_grid_order == ("tp", "pcp", "dp", "pp")
    assert replace(lattice, rank_grid_order=legacy.rank_grid_order).stage_ranks(1, 0) == (2, 3)
    parallel = ParallelSpec(tp=2, dp=2, pp=2)
    resolved = parallel.resolve_topology(sp=False, rank_table=(), pp_layer_partition=(1, 1))
    assert resolved.rank_grid_order == CANONICAL_RANK_GRID_ORDER


def test_rank_round_trips_and_fiber_partitions_with_permuted_axes() -> None:
    for order in permutations(CANONICAL_RANK_GRID_ORDER):
        lattice = RankLatticeSpec(tp=2, dp=3, pp=2, pcp=2, external_dp=2, rank_grid_order=order)
        assert lattice.world_size == 48
        for rank in range(lattice.world_size):
            coord = lattice.logical_rank_to_coord(rank)
            assert lattice.coord_to_logical_rank(coord) == rank
            assert coord["external_dp"] == rank // 24
        pcp_groups = lattice.pcp_groups()
        assert sorted(rank for group in pcp_groups for rank in group) == list(range(lattice.world_size))
        for first, second in pcp_groups:
            coord = lattice.logical_rank_to_coord(first)
            assert coord["pcp"] == 0
            coord["pcp"] = 1
            assert lattice.coord_to_logical_rank(coord) == second
    with pytest.raises(ModelingError, match="rank_fiber_fixed_coordinates_invalid"):
        lattice.ordered_fiber(("tp", "dp"), {"pp": 0})
    with pytest.raises(ModelingError, match="logical_rank_unmapped"):
        map_groups_to_physical(((0, 2),), (30, 40))


def test_physical_rank_map_uses_ordered_ep_and_dcp_lanes() -> None:
    physical = (90, 81, 74, 83, 62, 97, 100, 50, 43, 38, 29, 20, 17, 13, 9, 4)
    parallel = ParallelSpec(tp=2, dp=2, pp=2, pcp=2, dcp=Slot.of(8), ep=8)
    lattice = parallel.rank_lattice
    placement = _hardware(physical).validate_placement(parallel)
    stage_zero = (90, 81, 74, 83, 43, 38, 29, 20)
    assert placement.stage_ranks(1, 0) == (43, 38, 29, 20)
    assert placement.ep_group_ranks(1, 0, lane=2) == stage_zero
    assert lattice.ep_groups(physical) == lattice.dcp_groups(physical)
    assert lattice.dcp_groups(physical)[0] == stage_zero
    for group in lattice.dcp_groups(physical):
        for lane, rank in enumerate(group):
            coord = placement.coord_for_physical_rank(GlobalRank(rank))
            assert coord.dcp_lane == coord.ep_rank == lane
            assert placement.coord_for(coord.replica, coord.stage, coord.local_rank) == coord
    within_replica = replace(lattice, dcp=4)
    assert within_replica.dcp_groups()[0] == (0, 2, 1, 3)
    with pytest.raises(ModelingError, match="dcp_not_divisor_of_stage"):
        replace(lattice, dcp=12).dcp_groups()


def test_expert_tp_requires_complete_explicit_ep_positions() -> None:
    physical = (10, 30, 20, 40, 50, 70, 60, 80)
    machine = _hardware(physical)
    parallel = ParallelSpec(tp=4, pp=2, ep=2)
    assert Topology(machine, parallel).expert_tp_groups(replica=0, stage=1) == ((50, 60), (70, 80))
    full_table = ((10, 20), (30, 40), (50, 60), (70, 80))
    declared = ParallelSpec(tp=4, pp=2, ep=2, rank_table=Slot.of(full_table))
    assert machine.validate_placement(declared).ep_group_ranks(0, 1) == (50, 60)
    assert Topology(machine, declared).expert_tp_groups(replica=0, stage=1) == ((50, 70), (60, 80))
    lattice = declared.rank_lattice
    assert lattice.ep_groups(physical, rank_table=full_table) == full_table
    assert lattice.expert_tp_groups(physical, rank_table=full_table)[2:] == ((50, 70), (60, 80))
    incomplete = full_table[:-1]
    missing = ParallelSpec(tp=4, pp=2, ep=2, rank_table=Slot.of(incomplete))
    error = r"expert_tp_rank_table_incomplete:stage=1:missing=\(70, 80\)"
    with pytest.raises(ModelingError, match=error):
        Topology(machine, missing).expert_tp_groups(replica=0, stage=1)
    with pytest.raises(ModelingError, match=error):
        lattice.expert_tp_groups(physical, rank_table=incomplete)
    with pytest.raises(ModelingError, match=error):
        machine.validate_placement(missing)


def test_placement_requires_full_ep_table_with_singleton_expert_tp() -> None:
    machine = _hardware((0, 1, 2, 3))
    parallel = ParallelSpec(tp=2, dp=2, ep=2, rank_table=Slot.of(((0, 1),)))
    assert parallel.etp == 1
    with pytest.raises(ModelingError, match=r"expert_tp_rank_table_incomplete:stage=0:missing=\(2, 3\)"):
        machine.validate_placement(parallel)
    complete = ParallelSpec(tp=2, dp=2, ep=2, rank_table=Slot.of(((1, 0), (3, 2))))
    assert machine.validate_placement(complete).ep_group_ranks(1, 0) == (3, 2)


def test_fine_grained_tp_fails_closed_on_incompatible_layouts() -> None:
    lattice = RankLatticeSpec(tp=1, dp=2, pp=2)
    error = r"fine_grained_tp_crosses_pp_stage:stage=0:upstream=\(0, 1\):expected=\(0, 2\)"
    with pytest.raises(ModelingError, match=error):
        validate_fine_grained_tp_groups(lattice, 2)
    legacy = replace(lattice, rank_grid_order=("tp", "pcp", "dp", "pp"))
    with pytest.raises(ModelingError, match=error):
        validate_fine_grained_tp_groups(legacy, 2)
    with pytest.raises(ModelingError, match=error):
        local_tp_groups(_hardware((10, 20, 30, 40)), ParallelSpec(dp=2, pp=2), stage=0, width=2)
    for unsupported in (replace(lattice, external_dp=2), replace(lattice, pcp=2)):
        with pytest.raises(ModelingError, match="fine_grained_tp_unsupported_external_dp_or_pcp"):
            validate_fine_grained_tp_groups(unsupported, 2)
        assert len(validate_fine_grained_tp_groups(unsupported, 1)) == unsupported.world_size
    with pytest.raises(ModelingError, match="fine_grained_tp_not_divisor_of_stage"):
        validate_fine_grained_tp_groups(lattice, 3)


def test_fine_grained_tp_accepts_pd_decode_and_maps_physical_order() -> None:
    parallel = ParallelSpec(dp=4)
    physical = (40, 10, 30, 20)
    expected = ((40, 10), (30, 20))
    assert validate_fine_grained_tp_groups(parallel.rank_lattice, 2) == ((0, 1), (2, 3))
    assert validate_fine_grained_tp_groups(parallel.rank_lattice, 2, logical_to_physical=physical) == expected
    assert local_tp_groups(_hardware(physical), parallel, stage=0, width=2) == expected
    assert validate_fine_grained_tp_groups(RankLatticeSpec(tp=2, dp=1, pp=2), 2) == ((0, 1), (2, 3))


def test_mxfp_e8m0_global_pairs_follow_absolute_group_boundaries() -> None:
    quant = QuantFormatSpec(
        "MXFP4", 4, 4, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8, group_shape=(1, 32),
        scale_pack_multiple=2, scale_domain="global_pre_shard", pack_format="MXFP4_E8M0",
    )
    crossing = ((0, 1), (32, 96))
    assert quant.physical_bytes_for_box(crossing) == (32, 4, 0)
    assert quant.physical_bytes_for_box(((0, 1), (64, 128))) == (32, 2, 0)
    aligned = ((0, 6), (0, 65))
    assert quant.physical_bytes_for_box(aligned)[1] == 24
    assert replace(quant, scale_pack_multiple=1).physical_bytes_for_box(aligned)[1] == 18
    shard_local = replace(quant, scale_domain="shard_local_requant")
    assert shard_local.physical_bytes_for_box(crossing) == shard_local.physical_bytes((1, 64)) == (32, 2, 0)


def test_speculative_pmf_is_normalized_before_computing_survival() -> None:
    spec = SpeculativeSpec(draft_len=2, accepted_distribution=Slot.of((0.0, 5e-9, 1.0)))
    assert math.fsum(spec.acceptance_distribution()) == 1.0
    first, second = spec.acceptance_marginals()
    assert 0.0 <= second <= first <= 1.0
    expected = spec.expected_committed_tokens()
    assert 1.0 <= expected < 3.0
    assert expected == pytest.approx(2.999999995, abs=1e-15, rel=0)
    with pytest.raises(ModelingError, match="speculative_distribution_must_cover_all_accepted_counts"):
        SpeculativeSpec(draft_len=2, accepted_distribution=Slot.of((0.0, 0.0, 0.0)))


def test_speculative_accept_step_preserves_near_one_deficit() -> None:
    assert compute_speculative_accept_step(1.0, 2) == 3.0
    assert compute_speculative_accept_step(0.0, 2) == 1.0
    assert compute_speculative_accept_step(0.5, 2) == 1.75
    rate = 1.0 - 1e-10
    expected = compute_speculative_accept_step(rate, 2)
    assert expected < 3.0
    assert expected == pytest.approx(math.fsum((1.0, rate, rate * rate)), abs=1e-15, rel=0)
    assert compute_speculative_accept_step(math.nextafter(1.0, 0.0), 1) < 2.0
