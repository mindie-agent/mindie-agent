# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the Wave 5E-Math constraints on an assigned Ascend SKU."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from math import isclose

import pytest
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS, SimulationAdmissionMode
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, project_origin_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec, validate_fine_grained_tp_groups
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan, kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.pd_connector import PDConnector, PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.prediction.runtime.ledger import Ledger
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.resolve.stack_solvers import validate_sparse_kv_offload
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView
from tests.sim._support.clean_step import compile_clean_compiled_step, compose_clean_case

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(60),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SHARED_OVERLAP_FEATURE = "shared_expert_multistream_overlap"


@dataclass(frozen=True, slots=True)
class _PairMetrics:
    step_span_ns: int
    link_bytes: int
    hbm_bytes: int

    @classmethod
    def from_receipt(cls, receipt: EvaluatedOriginReceipt) -> _PairMetrics:
        return cls(
            receipt.summary.step_span_ns,
            sum(row.link_bytes for row in receipt.kernels),
            sum(row.hbm_total_bytes for row in receipt.kernels),
        )


def _check_zero_leak(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt) -> tuple[str, ...]:
    violations: list[str] = []
    if not plan.feature_plan.present or not receipt.feature_receipt.present:
        return ("missing-feature-evidence",)
    disabled = plan.feature_plan.value.disabled_feature_ids
    shared_streams = {"shared_stream", "compute_shared_expert"}
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    for _, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            row = evaluated.get(kernel.occurrence_key)
            if row is None:
                violations.append(f"missing-evaluated-kernel:{kernel.occurrence_key}")
                continue
            lineage = set(kernel.feature_lineage_ids).union(row.active_feature_flags)
            if (
                "multistream_overlap_shared_expert" in lineage
                or (kernel.stream_overlap.present and kernel.stream_overlap.value.stream_domain in shared_streams)
            ):
                lineage.add(_SHARED_OVERLAP_FEATURE)
            if (
                plan.feature_plan.value.phase == "decode"
                and row.capture_lineage.present
                and row.capture_lineage.value.capture.effective_capture_mode != "eager"
            ):
                lineage.add("aclgraph_decode_capture")
            for feature in sorted(lineage & disabled):
                violations.append(f"disabled-feature-leak/{feature}:{kernel.occurrence_key}")
    for entry in receipt.feature_receipt.value.entries:
        if entry.feature_id in disabled and (entry.executed or entry.evidence_op_keys):
            violations.append(f"disabled-feature-leak/{entry.feature_id}:{entry}")
    return tuple(violations)


def _evaluate_pair_arms(sku: str) -> tuple[OriginStepEvaluation, OriginStepEvaluation]:
    baseline = compose_clean_case(
        "kimi-k3",
        sku,
        options={
            "admission_mode": _PROBE,
            "quant": "bf16",
            "layers": 2,
            "tp": 2,
            "dp": 1,
            "ep": 2,
            "concurrency": 2,
            "multistream_overlap_shared_expert": False,
        },
    )
    req = StepRequest("decode", 1, 128, 2, scope="model", admission_mode=_PROBE)
    compiled = compile_clean_compiled_step(baseline, req, evaluate=False)
    built_graph = compiled.build_result
    table_slot = (
        Slot.of(deployment_primitives(built_graph.step.scenario))
        if deployment_primitives(built_graph.step.scenario).sku == built_graph.deployment.contract.hardware.sku
        else EMPTY_SLOT
    )
    poisoned_case = replace(
        built_graph.deployment.as_case(),
        runtime=replace(
            built_graph.deployment.runtime,
            kernels={
                **dict(built_graph.deployment.runtime.kernels),
                "overlap_shared_expert": True,
                "enable_shared_expert_overlap": True,
            },
        ),
    )

    def _run(arm_case) -> OriginStepEvaluation:
        spine = CanonicalOriginSpine(arm_case, primitive_table=table_slot, resource_fusion=False)
        env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
        plan = spine.compile_logical_program(
            compiled.verified_program,
            environment=env,
            request=built_graph.request,
            request_views=dict(built_graph.request.requests_by_replica),
            resource_fusion=False,
        )
        receipt = spine.evaluate(plan, scope=built_graph.request.scope, reuse_periodic_lowering=True)
        return project_origin_step(
            arm_case,
            built_graph.request,
            env,
            plan,
            receipt,
            primitive_table=deployment_primitives(built_graph.step.scenario),
            logical_nodes=compiled.verified_program.graph.nodes_by_rank,
        )

    return _run(built_graph.deployment.as_case()), _run(poisoned_case)


def _check_pd_arm(payload: int, spec: PdKvTransferSpec) -> tuple[str, ...]:
    violations: list[str] = []
    startup_ms = 1
    cut_ms = payload / 64
    connector = PDConnector({"bytes_per_s": 64_000, "hop_startup_us": 1000 * startup_ms}, transfer_spec=spec)
    engine = Engine(())
    ready = engine.submit("source_ready")
    policy = engine.submit("policy_eligible", release=startup_ms + cut_ms)
    reader = engine.submit("last_reader", release=startup_ms + cut_ms + 2)
    safe = engine.future("protocol_safe")
    releases: dict[int, Event] = {}

    def submit(generation: int) -> Event:
        return connector.submit_handoff(
            engine,
            PDHandoff.build(
                str(generation),
                (PDTransfer(0, 1, payload, source_storage="slot", source_version=generation),),
            ),
            source_ready_by_rank={0: ready},
            destination_ready_by_rank={1: ready},
            source_last_use_by_rank={0: reader},
            source_releases_out=releases,
            source_ack_by_rank={0: safe} if spec.protocol == "v2" else None,
            source_quiesced_by_rank={0: safe} if spec.protocol == "v1" else None,
            source_policy_eligible_by_rank={0: policy} if spec.protocol == "v1" else None,
        )

    complete = submit(1)
    engine.advance(until=(policy,))
    released = releases[0]
    if released.done or safe.done:
        violations.append(f"source-release-before-fence:{spec}")
    try:
        submit(2)
    except ModelingError as exc:
        if str(exc) != "pd_source_reuse_before_free:2":
            raise
    else:
        violations.append(f"source-reuse-before-release:{spec}")
        return tuple(violations)
    engine.resolve(safe)
    engine.advance(until=(released,))
    if released.time != reader.time or released.time is None:
        violations.append(f"source-release-fence-mismatch:{spec}")
    start = connector.handoff_start_ms("1")
    bound = connector.handoff_service_bound_ms("1")
    if start is None or bound is None or complete.time is None:
        violations.append(f"missing-directed-cut:{spec}")
    elif not (isclose(start, startup_ms) and isclose(bound, cut_ms) and isclose(complete.time - start, cut_ms)):
        violations.append(f"directed-cut-mismatch:{start}:{bound}:{complete.time}")
    domain = Ledger.domains(engine)["pd:prefill"]
    epoch = domain.epoch
    submit(2)
    if domain.epoch <= epoch:
        violations.append(f"epoch-did-not-advance:{spec}")
    engine.advance()
    iteration = ScheduledIteration(
        0, 0, released, 0, "decode", 1, 1, EMPTY_SLOT, "none", 0, {},
        complete, {}, {}, host_submits=((0, 0, ready),),
    )
    wall = iteration.obs_wall
    if not (0 <= wall.s_ns <= wall.a_ns <= wall.b_ns <= wall.w_ns):
        violations.append(f"invalid-wall-endpoints:{wall}")
    return tuple(violations)


def _check_pd_pair(payload: int) -> tuple[str, ...]:
    violations: list[str] = []
    for spec in (
        PdKvTransferSpec("blocking", protocol="v1", transport_path="roce", release_policy="delayed_free"),
        PdKvTransferSpec("blocking", protocol="v2", transport_path="ubmem"),
    ):
        violations.extend(_check_pd_arm(payload, spec))
    return tuple(violations)


def _check_sparse_offload_guards() -> tuple[str, ...]:
    violations: list[str] = []
    glm = load_model("glm-5.3-flash")
    validate_sparse_kv_offload(glm, "A3", sparse_kv_offload=True, kv_cache_dtype="bf16")
    try:
        validate_sparse_kv_offload(glm, "A5", sparse_kv_offload=True, kv_cache_dtype="bf16")
    except ModelingError as exc:
        if "P-22:sparse_kv_offload_a2_a3_only" not in str(exc):
            violations.append(f"unexpected-a5-error:{exc}")
    else:
        violations.append("missing-a5-sparse-offload-rejection")
    return tuple(violations)


def _check_speculative_pair(seq_len: int) -> tuple[str, ...]:
    violations: list[str] = []
    widths: list[int] = []
    for proposals in range(3):
        verify = RequestView("verify", 1, seq_len, True, "decode", draft_proposal_tokens=proposals)
        widths.append(verify.verify_query_len)
        for accepted in {0, proposals}:
            pmf = tuple(float(count == accepted) for count in range(proposals + 1))
            spec = SpeculativeSpec(proposals, accepted_distribution=Slot.of(pmf))
            tpot = seq_len / spec.expected_committed_tokens()
            if tpot != seq_len / (accepted + 1) or not seq_len / (proposals + 1) <= tpot <= seq_len:
                violations.append(f"speculative-cycle-tpot:{proposals}:{accepted}:{tpot}")
    if widths != [1, 2, 3]:
        violations.append(f"verify-row-monotonicity:{widths}")
    return tuple(violations)


def test_math_constraints_on_live_sku() -> None:
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    lhs = torch.ones((32, 64), device="npu:0", dtype=torch.int8)
    rhs = torch.ones((64, 32), device="npu:0", dtype=torch.int8)
    if callable(quant_matmul := getattr(torch_npu, "npu_quant_matmul", None)):
        scale = torch.ones(32, device="npu:0", dtype=torch.float32)
        token_scale = torch.ones_like(scale)
        multiplied = quant_matmul(lhs, rhs, scale, pertoken_scale=token_scale, output_dtype=torch.bfloat16)
        print(f"{sku}: torch_npu.npu_quant_matmul executed")
    else:
        assert sku.startswith("Ascend910_")
        activation = lhs.to(torch.bfloat16)
        weight = rhs.to(torch.bfloat16)
        scales, _ = torch_npu.npu_dynamic_quant(activation)
        assert scales.dtype == torch.int8 and scales.device.index == 0
        assert (scales == 127).all().item()
        multiplied = (scales.to(torch.bfloat16) / 127) @ weight
        print(f"{sku}: torch_npu.npu_dynamic_quant and NPU matmul executed")
    assert multiplied.device.index == 0 and multiplied.dtype in (torch.bfloat16, torch.float16)
    assert multiplied.numel() * multiplied.element_size() == 32 * 32 * 2
    assert (multiplied == 64).all().item()

    if torch_npu.npu.device_count() >= 2:
        group, = RankLatticeSpec(tp=2, dp=1, pp=1).tp_groups()
        assert group == (0, 1)
        peer = multiplied.to(f"npu:{group[1]}")
        assert peer.device.index == 1 and (peer == 64).all().item()
        reduced = multiplied + (peer * 2).to(f"npu:{group[0]}")
        assert reduced.device.index == 0 and (reduced == 192).all().item()
        torch_npu.npu.synchronize(1)

    lattice = RankLatticeSpec(tp=2, dp=2, pp=2)
    assert lattice.ordered_fiber(("tp", "dp"), {"pp": 0}) == (0, 1, 4, 5)
    with pytest.raises(ModelingError, match="^fine_grained_tp_crosses_pp_stage"):
        validate_fine_grained_tp_groups(RankLatticeSpec(tp=1, dp=2, pp=2), 2)
    quant = QuantFormatSpec(
        "MXFP4", 4, 4, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8, group_shape=(1, 32),
        scale_pack_multiple=2, scale_domain="global_pre_shard", pack_format="MXFP4_E8M0",
    )
    for rows, start, stop, expected in ((1, 32, 96, 4), (6, 0, 65, 24)):
        scale_pairs = (stop + 63) // 64 - start // 64
        scale_box = torch.ones((rows, scale_pairs, 2), device="npu:0", dtype=torch.uint8)
        assert scale_box.device.index == 0 and scale_box.sum().item() == expected
        assert scale_box.numel() * scale_box.element_size() == expected
        assert quant.physical_bytes_for_box(((0, rows), (start, stop)))[1] == expected
    torch_npu.npu.synchronize(0)

    spec = SpeculativeSpec(draft_len=2, accepted_distribution=Slot.of((0.0, 5e-9, 1.0)))
    assert 1.0 <= spec.expected_committed_tokens() <= 3.0

    clean, poisoned = _evaluate_pair_arms(sku)
    for step in (clean, poisoned):
        assert step.request.admission_mode is SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
        assert step.physical_plan.hardware_env.canonical_sku == sku
        assert step.physical_plan.feature_plan.value.moe.multistream_overlap_shared_expert is False
        conservation = step.evaluated_origin.subgraph_conservation.value
        assert conservation.is_clean and conservation.checked_entries > 0
        assert not _check_zero_leak(step.physical_plan, step.evaluated_origin)
    left = _PairMetrics.from_receipt(clean.evaluated_origin)
    right = _PairMetrics.from_receipt(poisoned.evaluated_origin)
    assert (right.step_span_ns - left.step_span_ns, right.link_bytes - left.link_bytes, right.hbm_bytes - left.hbm_bytes) == (0, 0, 0)

    plan = clean.physical_plan
    positive = {
        (item.replica, item.pp_stage, item.die, item.source_id, item.semantic_role)
        for item in plan.subgraph_demand.value.entries if item.required_aic_flops > 0
    }
    kernel = next(
        kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
        if kernel.spec.kind == "matrix" and kernel_work_totals(kernel)[0] > 0
        and (*kernel.subgraph_source_key, f"{kernel.occurrence_key[-1]}:compute") in positive
    )
    erased = replace(kernel, spec=replace(kernel.spec, m=0))
    mutated = replace(plan, kernels_by_rank=tuple(
        (rank, tuple(erased if item.occurrence_key == kernel.occurrence_key else item for item in kernels))
        for rank, kernels in plan.kernels_by_rank
    ))
    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_declared_aic_flops:"):
        mutated.validate_executable_abis()


def test_serving_offload_copy_on_live_npu() -> None:
    import torch
    import torch_npu
    from vllm_ascend.utils import enable_custom_op

    assert torch_npu.npu.device_count() > 0
    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    assert enable_custom_op()

    sizes = torch.tensor((32, 64), dtype=torch.int64)
    expected = torch.arange(96, dtype=torch.uint8)
    source = expected.to("npu:0")
    staging = torch.empty_like(expected, pin_memory=True)
    restored = torch.zeros_like(source)

    def pointers(tensor: torch.Tensor) -> torch.Tensor:
        address = tensor.data_ptr()
        return torch.tensor((address, address + 32), dtype=torch.int64)

    torch.ops._C_ascend.swap_blocks_batch(pointers(source), pointers(staging), sizes, 1)
    torch_npu.npu.synchronize(0)
    assert torch.equal(staging, expected)
    torch.ops._C_ascend.swap_blocks_batch(pointers(staging), pointers(restored), sizes, 0)
    torch_npu.npu.synchronize(0)
    assert torch.equal(restored.cpu(), expected)

    payload = restored.numel() * restored.element_size()
    assert not _check_pd_pair(payload)
    assert not _check_sparse_offload_guards()
    assert not _check_speculative_pair(payload)
