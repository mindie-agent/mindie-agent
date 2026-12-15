# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed bridge converting backend ``(Case, StepRequest)`` into clean-sheet ``ResolvedStep``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Final

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.explain import (
    CausalExplainMap,
    CausalExplainMapBuilder,
    CausalStage,
)
from mindie_agent.sim.frontend import FrontendCompiledStep
from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.modeling_contracts import Bottleneck
from mindie_agent.sim.ir.origin_receipt import BoundType, EvaluatedKernelReceipt
from mindie_agent.sim.resolve import ResolvedStep, resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
)
from mindie_agent.sim.spec.types import AdmissionTier, GraphCaptureMode

from .compare import extract_bottlenecks_ns

_NS_PER_US_INT: Final[int] = 1_000
_BOUND_TYPE_TO_BOTTLENECK: Final[Mapping[BoundType, Bottleneck]] = {
    "aic": Bottleneck.CUBE,
    "aiv": Bottleneck.VECTOR_ALU,
    "aicpu": Bottleneck.AICPU,
    "hbm": Bottleneck.HBM_SHARED,
    "l2": Bottleneck.L2,
    "link": Bottleneck.HCCL,
    "host_dma": Bottleneck.PCIE,
    "launch": Bottleneck.HOST_DISPATCH,
    "overlap_wait": Bottleneck.STREAM_WAIT_BUBBLE,
    "zero_work": Bottleneck.STREAM_WAIT_BUBBLE,
}


def _normalize_trace_id(layer: CausalStage, raw_id: str) -> str:
    if layer == "spec_field":
        return raw_id.removeprefix("spec:")
    if layer == "logical_op":
        return raw_id.removeprefix("op:")
    return raw_id


def build_explain_map(compiled: FrontendCompiledStep) -> CausalExplainMap:
    """Materialize a detached 6-stage ``CausalExplainMap`` without touching IR provenance."""
    receipt = compiled.evaluated_origin.value if compiled.evaluated_origin.present else None
    total_step_ns = 0
    if receipt is not None:
        s = receipt.summary
        total_step_ns = (
            s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
        )
    builder = CausalExplainMapBuilder(total_step_ns=total_step_ns)
    trace = compiled.build_result.explain_trace

    node_key_map: dict[str, tuple[CausalStage, str]] = {}
    spec_nodes: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {}
    policy_nodes: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {}
    op_nodes: dict[str, str] = {}
    for node in trace.nodes:
        norm_id = _normalize_trace_id(node.layer, node.node_id)
        node_key_map[node.node_id] = (node.layer, norm_id)
        if node.layer == "spec_field":
            spec_nodes[norm_id] = (node.label, node.payload_pairs)
        elif node.layer == "policy_decision":
            policy_nodes[norm_id] = (node.label, node.payload_pairs)
        else:
            op_nodes[norm_id] = node.label

    policy_specs: dict[str, list[str]] = defaultdict(list)
    op_policies: dict[str, list[str]] = defaultdict(list)
    op_specs: dict[str, list[str]] = defaultdict(list)
    for link in trace.links:
        src = node_key_map.get(link.src_id)
        dst = node_key_map.get(link.dst_id)
        if src is None or dst is None:
            continue
        if src[0] == "spec_field" and dst[0] == "policy_decision":
            policy_specs[dst[1]].append(src[1])
        elif src[0] == "policy_decision" and dst[0] == "logical_op":
            op_policies[dst[1]].append(src[1])
        elif src[0] == "spec_field" and dst[0] == "logical_op":
            op_specs[dst[1]].append(src[1])

    for sid, (label, tags) in spec_nodes.items():
        builder.add_spec_field(sid, label=label, tags=tags)
    for pid, (label, tags) in policy_nodes.items():
        pid_specs = tuple(policy_specs[pid]) if pid in policy_specs else ()
        builder.add_policy_decision(pid, label=label, from_spec_fields=pid_specs, tags=tags)
    known_ops: set[str] = set()
    for oid, label in op_nodes.items():
        known_ops.add(oid)
        oid_policies = tuple(op_policies[oid]) if oid in op_policies else ()
        oid_specs = tuple(op_specs[oid]) if oid in op_specs else ()
        builder.add_logical_op(
            oid, label=label, from_decisions=oid_policies, from_spec_fields=oid_specs,
        )

    eval_by_occ: dict[OccurrenceKey, EvaluatedKernelReceipt] = (
        {kr.occurrence_key: kr for kr in receipt.kernels} if receipt is not None else {}
    )
    bn_events: dict[Bottleneck, list[str]] = defaultdict(list)
    bn_kernel_ns: dict[Bottleneck, int] = defaultdict(int)
    default_policy = ("policy:model_structure",) if "policy:model_structure" in policy_nodes else ()
    has_capture_policy = "policy:capture" in policy_nodes

    for _, rank_ops in compiled.physical_plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
            sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
            kr = eval_by_occ.get(occ)
            dur_ns = (
                (kr.duration_ns if kr.duration_ns > 0 else round(kr.duration_us * _NS_PER_US_INT))
                if kr is not None
                else 0
            )
            for src_op in op.source_logical_ids:
                if src_op not in known_ops:
                    known_ops.add(src_op)
                    builder.add_logical_op(src_op, label=src_op, from_decisions=default_policy)
            from_dec = ("policy:capture",) if (has_capture_policy and op.capture_mode != "eager") else ()
            builder.add_physical_kernel(
                kid, symbol=sym, duration_ns=dur_ns, stream_id=op.stream_id,
                label=f"{op.family}:{sym}", from_logical_ops=op.source_logical_ids, from_decisions=from_dec,
            )
            if kr is not None:
                ev_id = f"evt:{kid}"
                builder.add_engine_event(
                    ev_id, duration_ns=dur_ns, stream_id=kr.stream_id,
                    label=f"{kr.core_type}:{kr.bound_type}", from_kernels=(kid,),
                )
                bn = _BOUND_TYPE_TO_BOTTLENECK[kr.bound_type]
                bn_events[bn].append(ev_id)
                bn_kernel_ns[bn] += dur_ns

    if receipt is not None:
        seen_bns: set[Bottleneck] = set()
        for bn, ns in extract_bottlenecks_ns(receipt, total_step_ns):
            seen_bns.add(bn)
            ev_list = tuple(bn_events[bn]) if bn in bn_events else ()
            builder.add_bottleneck(bn.value, duration_ns=ns, label=bn.value, from_events=ev_list)
        for bn, ev_ids in bn_events.items():
            if bn not in seen_bns:
                builder.add_bottleneck(bn.value, duration_ns=bn_kernel_ns[bn], label=bn.value, from_events=ev_ids)
    return builder.build()


def _decode_or_verify_ctx(request: DecodeRequest | VerifyRequest) -> int:
    return request.ctx


def _workload_step_geometry(request: StepWorkloadRequest) -> tuple[StepWorkloadRequest, int, int, int]:
    bs = request.bs
    if isinstance(request, PrefillRequest):
        return request, bs, request.prompt_len, request.prompt_len
    if isinstance(request, DenoiseRequest):
        return request, bs, 1, request.latent_tokens
    return request, bs, _decode_or_verify_ctx(request), 1


def case_and_request_to_resolved_step(
    case: Case,
    request: StepRequest | StepWorkloadRequest | None = None,
) -> ResolvedStep:
    """Convert a typed backend ``Case`` and ``StepRequest`` into a clean-sheet ``ResolvedStep``."""
    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    sku = case.machine.sku or case.machine.name
    num_devices = max(1, len(case.machine.dies))
    quant_val = (
        case.model.quant.value.name
        if case.model.quant.present and case.model.quant.value.name
        else UNSET
    )
    kv_dt = (
        case.model.quant.value.kv_dtype
        if case.model.quant.present and case.model.quant.value.kv_dtype
        else UNSET
    )
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: GraphCaptureMode | None = (
        "eager"
        if case.runtime.stack_context.raw_eager or raw_cap == "none"
        else "piecewise"
        if raw_cap == "piecewise"
        else "full_and_piecewise"
        if raw_cap == "full_and_piecewise"
        else "full"
        if raw_cap == "full"
        else None
    )
    is_cert = False
    if isinstance(request, StepRequest):
        is_cert = (
            request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
            and case.runtime.admission.stage_e_admission_mode
            == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        )
        seqs = (
            len(request.requests)
            if request.requests
            else (
                request.sequences
                if isinstance(request.sequences, int)
                else sum(request.sequences)
            )
        )
        bs = max(1, seqs)
        req_tokens = max((v.q_len for v in request.requests), default=request.tokens)
        req_ctx = max((v.context for v in request.requests), default=request.context)
        prompt_len = max(1, req_tokens if request.phase == "prefill" else req_ctx)
        workload_req: StepWorkloadRequest
        if request.phase == "prefill":
            workload_req = PrefillRequest(
                bs=bs, prompt_len=max(1, req_tokens), prefix_len=max(0, req_ctx),
            )
        elif request.phase == "denoise_step":
            workload_req = DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens))
        else:
            workload_req = DecodeRequest(bs=bs, ctx=max(1, req_ctx))
    elif request is not None:
        workload_req, bs, prompt_len, req_tokens = _workload_step_geometry(request)
    else:
        first_req = case.workload.requests[0] if case.workload.requests else None
        bs = max(1, len(case.workload.requests))
        prompt_len = first_req.prompt_tokens if first_req is not None else 128
        req_tokens = 1
        workload_req = DecodeRequest(bs=bs, ctx=prompt_len)
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"

    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=par.tp,
            dp=par.dp,
            ep=par.ep,
            pp=par.pp,
            pcp=par.pcp,
            dcp=dcp,
            sp=True if "sequence_parallel" in case.runtime.kernels else UNSET,
            pp_layer_partition=(
                case.runtime.pp_layer_partition.value
                if case.runtime.pp_layer_partition.present
                else UNSET
            ),
        ),
        env=RuntimeEnv(stack=case.runtime.stack_impl if case.runtime.stack_impl else UNSET),
        opt=OptimizationSpec(
            quant=quant_val,
            kv_cache_dtype=kv_dt,
            graph_capture=cap_mode if cap_mode is not None else UNSET,
            multistream_shared_expert=case.runtime.multistream_overlap_shared_expert,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_len,
            concurrency=bs,
            max_num_seqs=max(bs, case.runtime.max_num_seqs),
            max_num_batched_tokens=max(prompt_len * bs, case.runtime.max_num_batched_tokens),
            max_model_len=max(prompt_len + req_tokens + 64, case.runtime.max_model_len),
        ),
        expert=ExpertOverrides(
            layers=case.model.layers,
            n_routed_experts=case.model.num_experts if case.model.num_experts > 0 else UNSET,
            num_experts_per_tok=case.model.top_k if case.model.top_k > 0 else UNSET,
        ),
        admission_tier=tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=is_cert)
    return resolve_step(scenario, workload_req)
