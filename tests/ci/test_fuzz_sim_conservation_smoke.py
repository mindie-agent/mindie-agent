# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the conservation yardstick against clean-sheet spec/resolve/frontend and sealed IR."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.export.bundle import project_sealed_winner
from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx
from mindie_agent.sim.frontend import FrontendCompiledStep, admit_and_compile_step
from mindie_agent.sim.hub.evaluator import physical_request_views
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.reporting import prepare_msprof_trace
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    SimDiagnosticError,
    SimulationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier0


@dataclass(frozen=True, slots=True)
class ConservationConfig:
    model: str
    sku: str
    phase: Literal["prefill", "decode"] = "decode"
    quant: str = "bf16"
    layers: int = 1
    batch: int = 4
    seq_len: int = 128
    dp: int = 2
    tp: int = 1
    ep: int = 1

    def to_spec(self) -> SimulationSpec:
        return SimulationSpec(
            model=self.model,
            hardware=HardwareTarget(sku=self.sku, num_devices=max(1, self.dp * self.tp)),
            parallel=ParallelSpec(dp=self.dp, tp=self.tp, ep=self.ep),
            opt=OptimizationSpec(quant=self.quant),
            workload=WorkloadSpec(
                prompt_tokens=self.seq_len,
                output_tokens=16,
                concurrency=self.batch,
            ),
            expert=ExpertOverrides(layers=self.layers),
            admission_tier="structural_probe",
        )

    def compile_and_evaluate(self) -> tuple[Case, StepRequest, FrontendCompiledStep, EvaluatedOriginReceipt]:
        scenario = resolve_scenario(self.to_spec())
        local_bs = max(1, self.batch // self.dp) if self.dp > 1 else self.batch
        req_spec = (
            PrefillRequest(bs=local_bs, prompt_len=self.seq_len, prefix_len=0)
            if self.phase == "prefill"
            else DecodeRequest(bs=local_bs, ctx=self.seq_len)
        )
        step = resolve_step(scenario, req_spec)
        compiled = admit_and_compile_step(step, evaluate=True)
        case = compiled.build_result.deployment.as_case()
        step_req = StepRequest(
            self.phase,
            tokens=self.seq_len if self.phase == "prefill" else 1,
            context=0 if self.phase == "prefill" else self.seq_len,
            sequences=(self.batch // self.dp,) * self.dp if self.dp > 1 else self.batch,
            scope="model",
            admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
        )
        return case, step_req, compiled, compiled.evaluated_origin.value


@dataclass(frozen=True, slots=True)
class ConservationFinding:
    law_id: str
    root_signature: str
    detail: str
    status: Literal["VIOLATION", "INCOMPLETE"] = "VIOLATION"


A3 = ConservationConfig("qwen3-32b", "Ascend910_9362", batch=4, dp=2)
A5 = ConservationConfig("qwen3-32b", "Ascend950DT_9582", batch=2, dp=2)


def check_precision(
    config: ConservationConfig,
    compiled: FrontendCompiledStep,
) -> list[ConservationFinding]:
    """Law 1: forbid cross-generation precision tokens in lowered logical/physical views."""
    findings: list[ConservationFinding] = []
    is_a5 = config.sku.startswith("Ascend950")
    nodes = [node for _, rank_nodes in compiled.build_result.nodes_by_rank for node in rank_nodes]
    for node in nodes:
        if node.ports.native_tensor_view.present:
            port_text = str(node.ports.native_tensor_view.value.port).lower()
            if not is_a5 and any(tok in port_text for tok in ("fp8", "mxfp", "fp4")):
                findings.append(ConservationFinding("1", f"native-mx/{port_text}", f"{node.op_id}:{port_text}"))
            if is_a5 and "arch22" in port_text:
                findings.append(ConservationFinding("1", f"legacy-isa/{port_text}", f"{node.op_id}:{port_text}"))
    return findings


def check_memory(
    receipt: EvaluatedOriginReceipt,
    ledger: ResidentMemoryLedger,
    *,
    require_exact_total: bool = False,
) -> list[ConservationFinding]:
    """Law 2: resident memory ledger must match evaluated origin receipt static & die parity."""
    findings: list[ConservationFinding] = []
    max_total = max((die.total_used_bytes for die in ledger.dies), default=0)
    min_total = min((die.total_used_bytes for die in ledger.dies), default=0)
    max_weights = max((die.weights.logical_payload_bytes for die in ledger.dies), default=0)
    if max_weights <= 0 or max_weights > receipt.memory.weights_bytes:
        findings.append(
            ConservationFinding(
                "2",
                "stage-peak-origin-parity",
                f"weights={max_weights} vs receipt={receipt.memory.weights_bytes}",
            )
        )
    if require_exact_total and max_total != receipt.memory.total_used_bytes:
        findings.append(
            ConservationFinding(
                "2",
                "stage-peak-origin-parity",
                f"ledger={max_total} != receipt={receipt.memory.total_used_bytes}",
            )
        )
    if min_total != max_total:
        findings.append(
            ConservationFinding(
                "2",
                "stage-component-origin-parity",
                f"min_die={min_total} != max_die={max_total}",
            )
        )
    return findings


def check_dp(
    config: ConservationConfig,
    case: Case,
    plan: PhysicalKernelPlan,
) -> list[ConservationFinding]:
    """Law 4: verify DP replica request partitioning and rank-local attention geometry."""
    findings: list[ConservationFinding] = []
    dp = case.runtime.parallel.dp
    expected_local_batch = config.batch // dp
    if not plan.requests_by_replica:
        findings.append(
            ConservationFinding(
                "4", "missing-request-to-replica", "requests_by_replica is empty", status="INCOMPLETE",
            )
        )
    for rank, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            if not isinstance(kernel.spec, AttentionKernelSpec):
                continue
            if kernel.spec.variant == "mla_prolog":
                continue
            if kernel.spec.batch_size != expected_local_batch:
                findings.append(
                    ConservationFinding(
                        "4",
                        "rank-local-batch",
                        f"rank={rank} {kernel.occurrence_key[3]}: {kernel.spec.batch_size} != {expected_local_batch}",
                    )
                )
            q_ports = [port for port in kernel.input_ports if port.port_name in {"query", "q", "q_embed"}]
            if not q_ports:
                findings.append(
                    ConservationFinding(
                        "4",
                        "missing-rank-query-geometry",
                        f"rank={rank} {kernel.occurrence_key[3]} missing query port",
                        status="INCOMPLETE",
                    )
                )
            else:
                q_port = q_ports[0]
                if q_port.logical_shape and q_port.logical_shape[0] != kernel.spec.query_tokens:
                    findings.append(
                        ConservationFinding(
                            "4",
                            "rank-local-query-tokens",
                            f"rank={rank}: {q_port.logical_shape[0]} != {kernel.spec.query_tokens}",
                        )
                    )
    return findings


@pytest.fixture
def evaluated() -> list[tuple[Case, StepRequest, FrontendCompiledStep, EvaluatedOriginReceipt]]:
    return [config.compile_and_evaluate() for config in (A3, A5)]


def test_live_origin_arms_precision_memory_export_and_dp(
    evaluated: list[tuple[Case, StepRequest, FrontendCompiledStep, EvaluatedOriginReceipt]],
) -> None:
    for config, (case, step_req, compiled, receipt), token, signature in zip(
        (A3, A5), evaluated, ("fp8_e4m3", "arch22"), ("native-mx/", "legacy-isa/"), strict=True,
    ):
        assert not check_precision(config, compiled)

        rank0, nodes0 = compiled.build_result.nodes_by_rank[0]
        bad_node = replace(
            nodes0[0],
            ports=replace(
                nodes0[0].ports,
                native_tensor_view=Slot.of(TensorGeometry(port=PortName(token))),
            ),
        )
        bad_build = replace(
            compiled.build_result,
            nodes_by_rank=(
                (rank0, (bad_node, replace(nodes0[0], ports=replace(nodes0[0].ports, native_tensor_view=EMPTY_SLOT)))),
            ),
        )
        bad_compiled = replace(compiled, build_result=bad_build)
        findings = check_precision(config, bad_compiled)
        assert len(findings) == 1
        assert findings[0].root_signature.startswith(signature)

        plan = compiled.physical_plan
        views = physical_request_views(plan)
        assert receipt.memory.ledger.present
        assert not check_memory(receipt, receipt.memory.ledger.value, require_exact_total=True)
        ledger = Memory(case, workspace_tokens=1).resident_memory_ledger(
            compiled.verified_program.graph, plan, views, scheduled_by_die={},
        )
        assert not check_memory(receipt, ledger)
        assert not check_dp(config, case, plan)

        # Law 3: read-only export bundle and projections preserve origin step span.
        bundle = project_sealed_winner(
            receipt, plan, step_req, prompt_tokens=config.seq_len, output_tokens=16, model_name=config.model,
        )
        assert bundle.step_span_ns == receipt.summary.step_span_ns
        assert bundle.step_l_star_ns <= bundle.step_span_ns
        xlsx_proj = prepare_comparison_xlsx(bundle)
        assert xlsx_proj.summary.operator_rows == len(receipt.kernels)
        trace_proj = prepare_msprof_trace(bundle)
        assert trace_proj.summary.total_events > 0

        missing_plans = (
            replace(plan, requests_by_replica=()),
            replace(
                plan,
                kernels_by_rank=tuple(
                    (
                        rank,
                        tuple(
                            replace(kernel, input_ports=())
                            if isinstance(kernel.spec, AttentionKernelSpec)
                            else kernel
                            for kernel in kernels
                        ),
                    )
                    for rank, kernels in plan.kernels_by_rank
                ),
            ),
        )
        for bad_plan, expected in zip(
            missing_plans, ("missing-request-to-replica", "missing-rank-query-geometry"), strict=True,
        ):
            findings_dp = check_dp(config, case, bad_plan)
            assert findings_dp
            assert all(item.status == "INCOMPLETE" for item in findings_dp)
            assert expected in {item.root_signature for item in findings_dp}

        rank, kernels = plan.kernels_by_rank[0]
        attention = next(k for k in kernels if isinstance(k.spec, AttentionKernelSpec))
        query = next(p for p in attention.input_ports if p.port_name in {"query", "q", "q_embed"})
        bad_query = replace(
            query, port_name="q", logical_shape=(query.logical_shape[0] + 1, *query.logical_shape[1:]),
        )
        bad_attention = replace(
            attention,
            input_ports=tuple(bad_query if p == query else p for p in attention.input_ports),
        )
        bad_query_plan = replace(
            plan,
            kernels_by_rank=(
                (rank, tuple(bad_attention if k == attention else k for k in kernels)),
                *plan.kernels_by_rank[1:],
            ),
        )
        assert {item.root_signature for item in check_dp(config, case, bad_query_plan)} == {
            "rank-local-query-tokens",
        }


def test_missing_persistent_grant_breaks_memory_parity(
    evaluated: list[tuple[Case, StepRequest, FrontendCompiledStep, EvaluatedOriginReceipt]],
) -> None:
    case, _, compiled_a5, receipt_a5 = evaluated[1]
    plan = compiled_a5.physical_plan
    grant = PersistentBufferSpec(
        buffer_id="r0:synthetic_rope_coefficients",
        role="rope_coefficients",
        rank=0,
        layout=PhysicalTensorLayout(
            name="r0:synthetic_rope_coefficients",
            logical_shape=(128, 64),
            physical_shape=(128, 64),
            storage_format="ND",
            dtype=DTypeCode.BF16,
            payload_bytes=16_384,
            physical_bytes=16_384,
        ),
    )
    calculator = Memory(case, workspace_tokens=1)
    views = physical_request_views(plan)
    base = calculator.resident_memory_ledger(compiled_a5.verified_program.graph, plan, views, scheduled_by_die={})
    assert not check_memory(receipt_a5, base)
    granted_plan = replace(plan, persistent_buffers=(*plan.persistent_buffers, grant))
    rebuilt = calculator.resident_memory_ledger(
        compiled_a5.verified_program.graph, granted_plan, views, scheduled_by_die={},
    )
    base_die, = (d for d in base.dies if d.die_id == grant.rank)
    rebuilt_die, = (d for d in rebuilt.dies if d.die_id == grant.rank)
    assert rebuilt_die.total_used_bytes - base_die.total_used_bytes == grant.layout.physical_bytes == 16_384
    memory_findings = check_memory(receipt_a5, rebuilt)
    assert "stage-component-origin-parity" in {item.root_signature for item in memory_findings}


def _dp_batch_mismatch(config: ConservationConfig) -> tuple[ConservationFinding, ...]:
    case, _, compiled, _ = config.compile_and_evaluate()

    def truncate_attention(kernel: PhysicalKernelOp) -> PhysicalKernelOp:
        spec = kernel.spec
        if spec.kind != "attention" or spec.variant == "mla_prolog":
            return kernel
        sequence = spec.sequences[0]
        return replace(
            kernel,
            input_ports=(),
            spec=replace(spec, query_tokens=sequence[0], batch_size=1, sequences=(sequence,)),
        )

    plan = replace(
        compiled.physical_plan,
        kernels_by_rank=tuple(
            (rank, tuple(truncate_attention(kernel) for kernel in kernels))
            for rank, kernels in compiled.physical_plan.kernels_by_rank
        ),
    )
    return tuple(check_dp(config, case, plan))


def test_dp_batch_mismatch_survives_missing_query_geometry() -> None:
    config = replace(A3, model="deepseek-v3", sku="Ascend910_9362")
    findings = _dp_batch_mismatch(config)
    assert {(item.root_signature, item.status) for item in findings if item.status == "INCOMPLETE"} == {
        ("missing-rank-query-geometry", "INCOMPLETE"),
    }
    violations = [item for item in findings if item.status == "VIOLATION"]
    assert violations and {item.root_signature for item in violations} == {"rank-local-batch"}
    assert all(item.detail.endswith(": 1 != 2") for item in violations)


def test_unsupported_a5_quant_rejected_on_a3() -> None:
    unsupported = replace(A3, quant="mxfp8")
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
        resolve_scenario(unsupported.to_spec())
