# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the conservation yardstick against the public SDK and sealed IR."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from mindie_agent.sim.hub.evaluator import physical_request_views
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.public import reporting
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import evaluate_step
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.report import OriginReceipt
from mindie_agent.sim.schema.step import OriginStepEvaluation
from scripts.ci import fuzz_sim_conservation as fuzz
from scripts.ci.sim.math_fuzz_pairs import CONSERVATION_PAIRS, STAGE_E_PAIRS, PairResult

pytestmark = pytest.mark.tier0

A3 = fuzz.Config("qwen3-32b", "Ascend910_9382", batch=4, dp=2)
A5 = fuzz.Config("qwen3-32b", "Ascend950DT_9582", quant="w8a8_mxfp8", batch=2, dp=2)


def test_cli_checks_real_anchors_and_exports(tmp_path: Path) -> None:
    paths = [tmp_path / filename for filename in ("summary.json", "witness.json")]
    assert fuzz.main([
        "--count", "3", "--workers", "1", "--export-sample", "1",
        "--json-out", str(paths[0]), "--witness-out", str(paths[1]),
    ]) == 0
    report, witness = [json.loads(path.read_bytes()) for path in paths]
    assert report["total_configs_evaluated"] == 3
    assert report["checks_by_law"] == {"1": 3, "2": 3, "3": 1, "4": 3, "5": 3}
    assert set(report["violations_by_law"]) == {"1", "2", "3", "4", "5", "internal"}
    assert report["math_checks_by_law"] == {"6": 3, "7": 3, "8": 3, "pair-1": 1}
    assert report["math_violations_by_law"] == {"6": 0, "7": 0, "8": 0, "pair-1": 0}
    assert [entry["status"] for entry in report["mandatory_cells"]] == ["PASS"] * 3
    assert [entry["config"] for entry in report["mandatory_cells"]] == [asdict(config) for config in fuzz.ANCHORS[:3]]
    assert [entry["export"] for entry in report["mandatory_cells"]] == [True, False, False]
    assert witness == {
        "seed": fuzz.SEED, "crashes": 0, "worker_crash_batches": [], "violations": [],
        "incomplete": [], "mandatory_cells": [],
    }


@pytest.fixture
def evaluated() -> list[tuple[Case, OriginStepEvaluation, OriginReceipt]]:
    result = []
    for config in (A3, A5):
        case, request = config.compose()
        step = evaluate_step(case, request)
        assert isinstance(step, OriginStepEvaluation)
        result.append((case, step, reporting.evaluate_origin(case, step_eval=step)))
    return result


def test_live_origin_arms_precision_memory_and_dp(
    evaluated: list[tuple[Case, OriginStepEvaluation, OriginReceipt]],
) -> None:
    for config, (case, step, origin), token, signature in zip(
        (A3, A5), evaluated, ("fp8_e4m3", "arch22"), ("native-mx/", "legacy-isa/"), strict=True,
    ):
        assert not list(fuzz.check_precision(config, step))
        row = next(row for row in step.operators if row.logical_op.present)
        assert isinstance(row.logical_op, Slot)
        bad_node = replace(
            row.logical_op.value,
            ports=replace(
                row.logical_op.value.ports,
                native_tensor_view=Slot.of(TensorGeometry(port=PortName(token))),
            ),
        )
        bad_row = replace(row, logical_op=Slot.of(bad_node))
        bad_step = replace(step, operators=(bad_row, replace(row, logical_op=EMPTY_SLOT)))
        findings = list(fuzz.check_precision(config, bad_step))
        assert len(findings) == 1
        assert findings[0].root_signature.startswith(signature)

        memory = fuzz.resident_memory(step)
        assert not list(fuzz.check_memory(origin, memory))
        assert not list(fuzz.check_dp(config, case, step))
        missing = (
            replace(step.physical_plan, requests_by_replica=()),
            replace(step.physical_plan, kernels_by_rank=tuple(
                (rank, tuple(replace(kernel, input_ports=()) if isinstance(kernel.spec, AttentionKernelSpec) else kernel
                             for kernel in kernels))
                for rank, kernels in step.physical_plan.kernels_by_rank
            )),
        )
        for plan, expected in zip(missing, ("missing-request-to-replica", "missing-rank-query-geometry"), strict=True):
            findings_dp = list(fuzz.check_dp(config, case, replace(step, physical_plan=plan)))
            assert findings_dp
            assert all(isinstance(item, fuzz.Incomplete) and item.status == "INCOMPLETE" for item in findings_dp)
            assert expected in {item.root_signature for item in findings_dp}

        rank, kernels = step.physical_plan.kernels_by_rank[0]
        attention = next(kernel for kernel in kernels if isinstance(kernel.spec, AttentionKernelSpec))
        query = next(port for port in attention.input_ports if port.port_name == "query")
        bad_query = replace(query, port_name="q", logical_shape=(query.logical_shape[0] + 1, *query.logical_shape[1:]))
        bad_attention = replace(attention, input_ports=tuple(
            bad_query if port == query else port for port in attention.input_ports
        ))
        bad_plan = replace(step.physical_plan, kernels_by_rank=(
            (rank, tuple(bad_attention if kernel == attention else kernel for kernel in kernels)),
            *step.physical_plan.kernels_by_rank[1:],
        ))
        assert {item.root_signature for item in fuzz.check_dp(
            config, case, replace(step, physical_plan=bad_plan),
        )} == {"rank-local-query-tokens"}


def test_missing_rope_grant_breaks_memory_parity(
    evaluated: list[tuple[Case, OriginStepEvaluation, OriginReceipt]],
) -> None:
    case, step_a5, origin_a5 = evaluated[1]
    grant, = (grant for grant in step_a5.physical_plan.persistent_buffers if grant.role == "rope_coefficients")
    _, _, graph, _ = compile_origin_step(case, step_a5.request)
    calculator = Memory(case, workspace_tokens=1)
    views = physical_request_views(step_a5.physical_plan)
    memory = calculator.resident_memory_ledger(graph, step_a5.physical_plan, views, scheduled_by_die={})
    assert not list(fuzz.check_memory(origin_a5, memory))
    plan = replace(step_a5.physical_plan, persistent_buffers=tuple(
        item for item in step_a5.physical_plan.persistent_buffers if item != grant
    ))
    rebuilt = calculator.resident_memory_ledger(graph, plan, views, scheduled_by_die={})
    die, = (die for die in memory.dies if die.die_id == grant.rank)
    rebuilt_die, = (die for die in rebuilt.dies if die.die_id == grant.rank)
    assert die.total_used_bytes - rebuilt_die.total_used_bytes == grant.layout.physical_bytes == 16_384
    memory_findings = list(fuzz.check_memory(origin_a5, rebuilt))
    assert {item.root_signature for item in memory_findings} == {
        "stage-component-origin-parity", "stage-peak-origin-parity",
    }


def _dp_batch_mismatch(config: fuzz.Config) -> tuple[fuzz.Violation | fuzz.Incomplete, ...]:
    case, request = config.compose()
    step = evaluate_step(case, request)
    assert isinstance(step, OriginStepEvaluation)

    def truncate_attention(kernel: PhysicalKernelOp) -> PhysicalKernelOp:
        spec = kernel.spec
        if spec.kind != "attention" or spec.variant == "mla_prolog":
            return kernel
        sequence = spec.sequences[0]
        return replace(kernel, input_ports=(), spec=replace(
            spec, query_tokens=sequence[0], batch_size=1, sequences=(sequence,),
        ))

    plan = replace(step.physical_plan, kernels_by_rank=tuple(
        (rank, tuple(truncate_attention(kernel) for kernel in kernels))
        for rank, kernels in step.physical_plan.kernels_by_rank
    ))
    return tuple(fuzz.check_dp(config, case, replace(step, physical_plan=plan)))


def test_dp_batch_mismatch_survives_missing_query_geometry() -> None:
    config = replace(A3, model="deepseek-v3", sku="Ascend910_9362")
    findings = _dp_batch_mismatch(config)
    assert [(item.root_signature, item.status) for item in findings if isinstance(item, fuzz.Incomplete)] == [
        ("missing-rank-query-geometry", "INCOMPLETE"),
    ]
    violations = [item for item in findings if isinstance(item, fuzz.Violation)]
    assert violations and {item.root_signature for item in violations} == {"rank-local-batch"}
    assert all(item.detail.endswith(": 1 != 2") for item in violations)


def test_mandatory_grid_retains_unsupported_and_failing_configs() -> None:
    unsupported, broken, passing = configs = (
        replace(A3, quant=A5.quant), replace(A3, model="deepseek-v3", sku="Ascend910_9362"), A5,
    )
    findings = _dp_batch_mismatch(broken)
    failure = fuzz.Assessment(
        tuple(item for item in findings if isinstance(item, fuzz.Violation)), (),
        incomplete=tuple(item for item in findings if isinstance(item, fuzz.Incomplete)),
    )
    rejected = fuzz.assess(unsupported)
    data = fuzz.report_data(
        len(configs), fuzz.SEED, 1, 0,
        [(unsupported, False, rejected), (broken, False, failure), (passing, False, fuzz.assess(passing))],
        len(configs), Counter({rejected.rejection: 1}), [], 0.0, 0.0, [], PairResult(None, ()), (),
    )
    assert data["total_configs_evaluated"] == 3
    assert data["mandatory_failures"] == 2
    assert [cell["config"] for cell in data["mandatory_cells"]] == [asdict(cfg) for cfg in configs]
    assert [cell["status"] for cell in data["mandatory_cells"]] == ["REJECTED", "FAIL", "PASS"]
    assert data["mandatory_cells"][0]["rejection"] == "quant_unsupported_on_hardware"
    assert data["mandatory_cells"][1]["violations"][0]["root_signature"] == "rank-local-batch"
    assert data["incomplete"][0]["status"] == "INCOMPLETE"


def test_math_fuzz_pair_catalog() -> None:
    pairs = (*CONSERVATION_PAIRS, *STAGE_E_PAIRS)
    assert len({pair.pair_id for pair in pairs}) == len(pairs)
    assert {pair.suite for pair in CONSERVATION_PAIRS} == {"conservation"}
    assert {pair.suite for pair in STAGE_E_PAIRS} == {"stage_e"}
    assert {"stage-resident-hbm", "dp-local-batch", "collective-payload"} <= {pair.pair_id for pair in pairs}
    assert all(pair.reference != pair.comparison and pair.quantity for pair in pairs)
