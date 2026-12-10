# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend shipping policies and pre-evaluation bindings."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from math import prod
from typing import Literal, TypeVar

from mindie_agent.contracts.ir.capability import (
    CanonicalFieldEncoder,
    CapabilityGap,
    ConditionExpr,
    MutualExclusionRule,
    PolicyDisposition,
    QualificationContext,
    QualifiedPolicy,
    ResolvedCaptureDomainBinding,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.types import Phase
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.expert_slots import flashcomm1_pipeline_supported
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.feature_plan import (
    CaptureBoundaryPolicy,
    EngineFeatureEssenceIR,
    qualified_force_eplb_mode,
)
from mindie_agent.sim.ir.linear_sharding import MeshAxisSpec, MeshTopology
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan

CaptureMode = Literal["eager", "full", "piecewise", "mixed"]
CaptureModes = tuple[tuple[Phase, CaptureMode], ...]
DEFAULT_CAPTURE: CaptureModes = (("prefill", "eager"), ("decode", "full"))
STACK_ID = "vllm_ascend"
DEFAULT_STACK_REVISION = "shipping"
_SUPPORTED_ARCHES = ("A2", "A3", "A5")
_FUSIONS = (
    ("flatquant_kronecker_fusion", "aclnnFlatQuantV2"),
    ("mla_prolog", "aclnnMlaPrologV4WeightNz"),
    ("fused_dispatch_combine", "aclnnMoeDistributeDispatchCombine"),
    ("norm_quant", "aclnnRmsNormDynamicQuant"),
)
_DEFERRED_PRIMITIVES = ("updatablegraph", "dcci", "sqcq", "load3d", "nddma")


def _on(subject: str) -> ConditionExpr:
    return ConditionExpr(subject, "eq", True)


def _off(subject: str) -> ConditionExpr:
    return ConditionExpr(subject, "eq", False)


_RULES = (
    MutualExclusionRule("MX-01", (_on("dbo"),), (_off("dbo"),),
                        "Dual batch overlap is unavailable", "Disable dual batch overlap"),
    MutualExclusionRule("MX-02", (_on("sequence_parallel"),), (_off("quantized_allreduce"),),
                        "FlashComm1 conflicts with quantized allreduce", "Disable either feature"),
    MutualExclusionRule("MX-03", (_on("sequence_parallel"),), (
        ConditionExpr("mesh.tp", "ge", 2), _on("sequence_parallel_pipeline_supported"),
        ConditionExpr("arch", "in", _SUPPORTED_ARCHES), _on("sequence_parallel_ep_supported"),
    ), "FlashComm1 requires a supported TP group and caller", "Use TP >= 2 on A2, A3 or A5 with a supported caller"),
    MutualExclusionRule("MX-04", (_on("fused_dispatch"),), (_off("shared_expert_overlap"),),
                        "Fused dispatch conflicts with shared expert overlap", "Disable either feature"),
    MutualExclusionRule("MX-05", (_on("fused_dispatch"),), (_on("fused_dispatch_supported"),),
                        "Fused dispatch requires an eligible architecture, mode and EP group", "Use a supported EP caller"),
    MutualExclusionRule("MX-06", (_on("mla_prolog"),), (
        _on("model.has_mla"), _on("mla_prolog_dtype_supported"), _on("mla_prolog_abi"),
        ConditionExpr("role", "ne", "pd_prefill"), _off("model.is_standalone_draft"),
        _off("sparse_dcp"), _off("model.unabsorbed_mla"), _off("model.mla_qkv_a_gate_fused"),
    ), "MLA prolog requires matching role, operand types and ABI", "Use an eligible MLA caller"),
    MutualExclusionRule("MX-07", (_on("local_projection_tp"),), (
        _on("model.is_moe"), ConditionExpr("mesh.tp", "eq", 1), ConditionExpr("mesh.pcp", "eq", 1),
        _on("projection_widths_divide_dp"), ConditionExpr("role", "eq", "pd_decode"), _on("capture"),
        _on("recompute_scheduler"), ConditionExpr("model.connector", "eq", "preempt_offload"),
        _off("shared_expert_partition_conflict"),
    ), "Local projection TP requires an aligned PD decode caller", "Align projection rules with the DP group"),
    MutualExclusionRule("MX-08", (_on("sparse_kv_offload"),), (
        ConditionExpr("arch", "in", ("A2", "A3")), ConditionExpr("role", "eq", "pd_decode"),
        ConditionExpr("mesh.pcp", "eq", 1), ConditionExpr("mesh.dcp", "eq", 1),
        ConditionExpr("mesh.pp", "eq", 1), _on("model.is_sparse"),
        ConditionExpr("model.connector", "ne", "preempt_offload"), _off("model.has_sfa_packed_fp8_kv"),
    ), "Sparse KV offload requires supported sparse PD decode", "Use an eligible A2 or A3 caller"),
    MutualExclusionRule("MX-09", (_on("context_parallel"),), (_on("context_parallel_supported"),),
                        "Context parallel geometry is unsupported", "Use a supported PCP/DCP combination"),
    MutualExclusionRule("MX-10", (_on("recover_state"),), (_on("recover_state_supported"),),
                        "Recurrent recovery requires compatible speculative decoding", "Use a supported recurrent caller"),
    MutualExclusionRule("MX-11", (_on("force_eplb"),), (_on("force_eplb_supported"),),
                        "Forced EPLB requires aligned expert placement", "Use a supported MoE EP group"),
    MutualExclusionRule("MX-12", (_on("eplb"),), (
        _on("model.is_moe"), ConditionExpr("mesh.ep", "ge", 2), _off("model.expert_offload"),
        _off("model.elastic_ep"),
    ), "EPLB requires resident experts on an EP group", "Disable expert offload or elastic placement"),
    MutualExclusionRule("MX-13", (_on("quantized_allreduce"),), (_on("quantized_allreduce_supported"),),
                        "Quantized allreduce requires supported wire format and TP", "Use a supported collective caller"),
    MutualExclusionRule("MX-14", (_on("capture_or_compile"),), (_off("raw_eager"), _off("fa3_decode_only")),
                        "Capture or compiler mode conflicts with the execution path", "Use an eligible capture mode"),
    MutualExclusionRule("MX-15", (_on("kv_nz"),), (
        _on("model.has_mla"), _off("model.is_sparse"), ConditionExpr("role", "eq", "pd_decode"),
    ), "KV NZ requires dense MLA PD decode", "Disable KV NZ for this caller"),
    MutualExclusionRule("kv_trace_release_pin", (_on("model.kv_trace"),), (_on("kv_trace_supported"),),
                        "KV trace requires the v0.34.0rc1 release pin", "Select the supported release or disable KV trace"),
)


_CanonicalValue = TypeVar("_CanonicalValue")


@dataclass(frozen=True, slots=True)
class FrameworkCapabilityCatalog:
    stack_id: str
    stack_revision: str
    default_capture_by_phase: CaptureModes
    piecewise_requires_explicit_flag: bool = True
    shipped_knobs: frozenset[str] = frozenset()
    supported_quant_formats: frozenset[str] = frozenset()
    shipped_abi_symbols: frozenset[str] = frozenset()
    abi_fusion_map: tuple[tuple[str, str], ...] = ()
    mutual_exclusions: tuple[MutualExclusionRule, ...] = ()
    max_concurrent_graphs: int = 6


def kv_trace_supported(stack_revision: str) -> bool:
    return stack_revision == StackReleasePin.ASCEND_V0340RC1.value


def capability_catalog(stack_revision: str = DEFAULT_STACK_REVISION) -> FrameworkCapabilityCatalog:
    return FrameworkCapabilityCatalog(
        STACK_ID, stack_revision, DEFAULT_CAPTURE,
        shipped_knobs=frozenset({
            "capture", "sequence_parallel", "sharding", "fused_dispatch", "shared_expert_overlap",
            "mla_prolog", "sparse_kv_offload", "context_parallel", "recover_state", "force_eplb",
            "eplb", "quantized_allreduce", "kv_nz", "kv_transfer", "speculative", "async_scheduling",
        }) | ({"kv_trace"} if kv_trace_supported(stack_revision) else frozenset()),
        supported_quant_formats=frozenset({
            "BF16", "FP16", "W8A8_DYNAMIC", "W8A8_STATIC", "W4A8_DYNAMIC", "INT8_KV",
            "W4A4_FLATQUANT_DYNAMIC", "MXFP4", "MXFP8", "NVFP4", "FP8", "FP8_KV",
        }),
        shipped_abi_symbols=frozenset(symbol for _, symbol in _FUSIONS) | {
            "aclnnMlaPrologV3WeightNz", "aclnnDynamicMxQuant", "aclnnMatmul",
            "aclnnAdd", "aclnnScatterPaKvCache", "ScatterPaCache",
        },
        abi_fusion_map=_FUSIONS, mutual_exclusions=_RULES,
    )


@dataclass(frozen=True, slots=True)
class AscendQualifiedPolicy(QualifiedPolicy):
    policy: EngineFeatureEssenceIR = field(default_factory=EngineFeatureEssenceIR)
    capture_modes: CaptureModes = DEFAULT_CAPTURE
    context_sha256: str = ""


def _matches(expr: ConditionExpr, facts: dict[str, int | float | bool | str]) -> bool:
    actual, expected = facts.get(expr.subject, False), expr.value
    if expr.op == "eq":
        return actual == expected
    if expr.op == "ne":
        return actual != expected
    if expr.op in {"in", "not_in"}:
        return isinstance(expected, tuple) and ((actual in expected) == (expr.op == "in"))
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return False
    match expr.op:
        case "gt":
            return actual > expected
        case "ge":
            return actual >= expected
        case "lt":
            return actual < expected
        case "le":
            return actual <= expected
        case "divisible_by":
            return expected != 0 and actual % expected == 0
    raise ModelingError(f"unknown_condition_operator:{expr.op}")


def _facts(policy: EngineFeatureEssenceIR, ctx: QualificationContext, modes: CaptureModes) -> dict[str, int | float | bool | str]:
    model = dict(ctx.model_facts)
    axes = dict(ctx.mesh_axis_sizes)
    tp, dp, ep, pp, pcp, dcp, expert_tp = (
        axes.get(axis, 1) for axis in ("tp", "dp", "ep", "pp", "pcp", "dcp", "expert_tp")
    )
    arch = ctx.hw_arch.upper()
    moe, mla, sparse = (bool(model.get(key)) for key in ("is_moe", "has_mla", "is_sparse"))
    eager = ctx.raw_eager_baseline or ctx.track == "raw_eager"
    sp = policy.sequence_parallel.enabled
    fused = policy.expert_placement.fused_dispatch_combine_level
    qar = policy.quantized_comm.allreduce_format.value if policy.quantized_comm.allreduce_format.present else None
    capture = any(mode != "eager" for _, mode in modes)
    mesh = MeshTopology(tuple(MeshAxisSpec(axis, size) for axis, size in ctx.mesh_axis_sizes), tp * dp * pp * pcp)
    widths = tuple(
        width if isinstance(width, int) else width.resolve(mesh)
        for rule in policy.sharding.rules
        for partition in (*rule.weight_partitions, *rule.input_partitions, *rule.output_partitions,
                          *(part for override in rule.child_partition_overrides for part in override.partitions))
        if partition.mesh_axis == "dp"
        for width in (partition.shard_width,)
    )
    return {
        **{f"model.{key}": value for key, value in model.items()},
        **{f"mesh.{axis}": value for axis, value in axes.items()},
        "arch": arch, "role": ctx.role, "mesh.tp": tp, "mesh.ep": ep, "mesh.pp": pp,
        "mesh.pcp": pcp, "mesh.dcp": dcp,
        "dbo": bool(model.get("dual_batch_overlap")),
        "sequence_parallel": sp, "quantized_allreduce": qar is not None,
        "sequence_parallel_ep_supported": ep % tp == 0 if moe else ep == 1,
        "sequence_parallel_pipeline_supported": flashcomm1_pipeline_supported(
            pp, moe, kda_with_hyper_connections=bool(model.get("has_kda") and model.get("has_mhc_sinkhorn")),
        ),
        "shared_expert_overlap": bool(model.get("shared_expert_overlap")),
        "fused_dispatch": fused > 0,
        "fused_dispatch_supported": moe and ep > 1 and arch in {"A3", "A5"} and (
            fused == 1 or (fused in {2, 3} and ep <= 64)
        ),
        "kv_trace_supported": kv_trace_supported(ctx.stack_revision),
        "mla_prolog": bool(model.get("enable_mlapo")),
        "mla_prolog_abi": bool(ctx.available_abi_symbols & {"aclnnMlaPrologV3WeightNz", "aclnnMlaPrologV4WeightNz"}),
        "mla_prolog_dtype_supported": all(
            dtype.lower() in ({"bf16", "bfloat16", "int8", "w8a8", "mxfp8", "fp8_e4m3", "float8_e4m3fn"}
                               if arch == "A5" else {"int8", "w8a8"} |
                               ({"bf16", "bfloat16"} if arch == "A3" and "aclnnMlaPrologV3WeightNz"
                                in ctx.available_abi_symbols else set()))
            for role, dtype in ctx.operand_dtypes if role in {"weight", "attention_weight"}
        ) and arch in _SUPPORTED_ARCHES,
        "sparse_dcp": sparse and dcp > 1,
        "local_projection_tp": any(width > 1 for width in widths) or bool(model.get("local_projection_tp")),
        "projection_widths_divide_dp": all(dp % width == 0 for width in widths),
        "shared_expert_partition_conflict": bool(model.get("shared_expert_partition_conflict")),
        "capture": capture, "recompute_scheduler": ctx.recompute_scheduler_enable or policy.kv_cache.recompute_scheduler_enable,
        "sparse_kv_offload": bool(model.get("sparse_kv_offload")),
        "context_parallel": pcp > 1 or dcp > 1,
        "context_parallel_supported": (pcp == 1 or not model.get("has_gdn")) and (
            dcp == 1 or (dcp <= tp and (mla or sparse)
                         and policy.kv_cache.kvpp_group_size == 1 and not model.get("has_engram"))),
        "recover_state": policy.speculative.recover_recurrent_state_enabled,
        "recover_state_supported": policy.speculative.num_speculative_tokens > 0 and pp == dcp == 1
        and bool((model.get("has_gdn") and pcp == 1) or model.get("has_kda")),
        "force_eplb": bool(model.get("force_eplb")),
        "force_eplb_supported": force_eplb_mode(
            arch, moe=moe, sp=sp, tp=tp, dp=dp, ep=ep, dcp=dcp, pcp=pcp, expert_tp=expert_tp,
        ).present,
        "eplb": policy.expert_placement.enable_dynamic_rebalance,
        "quantized_allreduce_supported": qar is not None and (
            (qar.format_id.lower() in {"int8", "w8a8"} and ((arch == "A2" and 2 <= tp <= 8) or
             (arch == "A5" and int(model.get("quantized_allreduce_min_numel", 0)) > 0)))
            or (qar.format_id.lower() == "mxfp8" and arch == "A5" and tp in {1, 2, 4, 8})),
        "capture_or_compile": capture or policy.capture.enable_compiler_fusion,
        "raw_eager": eager, "fa3_decode_only": bool(model.get("fa3")) and modes == DEFAULT_CAPTURE,
        "kv_nz": policy.kv_cache.enable_kv_nz,
    }


def eligible_qwen4_exp_builders(layers: Iterable[LayerPlan]) -> bool:
    """Qualify the modeled QSA, GDN and PLE inventory of one worker component."""
    def qsa(layer: LayerPlan) -> bool:
        return layer.attention == "gqa" and (
            layer.indexer_kind == "qsa" or (
                not layer.indexer_kind and layer.indexer and layer.indexer_type == "full" and not layer.compress_ratio
            )
        )

    inventory = tuple(layers)
    return any(map(qsa, inventory)) and all(layer.attention == "gdn" or qsa(layer) for layer in inventory)


def force_eplb_mode(
    arch: str, *, moe: bool, sp: bool, tp: int, dp: int, ep: int, dcp: int, pcp: int = 1,
    expert_tp: int = 1,
) -> Slot[str]:
    mode = qualified_force_eplb_mode(arch, moe, sp, tp, dp, ep, dcp, pcp, expert_tp=expert_tp)
    return EMPTY_SLOT if mode == "off" else Slot.of(mode)


def capture_modes(capture: CaptureBoundaryPolicy, *, eager: bool = False) -> CaptureModes:
    if eager:
        return (("prefill", "eager"), ("decode", "eager"))
    if capture.mode_by_phase:
        return capture.mode_by_phase
    if capture.mode != "eager":
        return (("prefill", capture.mode), ("decode", capture.mode))
    return DEFAULT_CAPTURE


def qualify_policy(policy: EngineFeatureEssenceIR, ctx: QualificationContext) -> QualifiedPolicy:
    catalog = capability_catalog(ctx.stack_revision)
    default_capture = policy.capture == CaptureBoundaryPolicy()
    modes = capture_modes(policy.capture, eager=default_capture and (ctx.raw_eager_baseline or ctx.track == "raw_eager"))
    facts = _facts(policy, ctx, modes)
    gaps = []
    dispositions = []
    def rule_key(item: MutualExclusionRule) -> tuple[str, str, str, str]:
        return item.rule_id, item.when[0].subject, item.reason, item.remediation

    for rule in sorted(catalog.mutual_exclusions, key=rule_key):
        if all(_matches(expr, facts) for expr in rule.when) and not all(_matches(expr, facts) for expr in rule.requires):
            subject = rule.when[0].subject
            dispositions.append(PolicyDisposition(subject, "rejected", rule.rule_id, "hardware_gate"))
            gaps.append(CapabilityGap(rule.rule_id, "STACK_POLICY_UNSUPPORTED", "framework_shipping",
                                      STACK_ID, ctx.stack_revision, subject, rule.reason,
                                      remediation=rule.remediation, phase=ctx.phase, role=ctx.role, hw_arch=ctx.hw_arch))
    for feature in sorted(ctx.hardware_caps | policy.fusions.enabled_passes | {
        key for key, value in ctx.model_facts if value is True
    }):
        compact = feature.casefold().replace("_", "").replace("-", "")
        if feature.casefold().startswith("sk_") or "superkernel" in compact:
            capability = "SuperKernel"
        elif any(name in compact for name in _DEFERRED_PRIMITIVES):
            capability = feature
        else:
            continue
        gaps.append(CapabilityGap(
            f"simulation:{feature}", "SIM_CAPABILITY_GAP_V021", "simulation", "sim_core",
            ctx.stack_revision, feature,
            f"Unsupported capability: {capability} is not modeled in the current simulator",
            phase=ctx.phase, role=ctx.role, hw_arch=ctx.hw_arch,
        ))
    for issue, active in (
        ("graph_pool_limit", policy.capture.max_concurrent_graphs > catalog.max_concurrent_graphs),
        ("fixed_prefill_buckets_required", next((mode for phase, mode in reversed(modes) if phase == "prefill"), "") == "full" and not any(
            bucket.domain == "prefill_tokens" and bucket.buckets for bucket in policy.capture.bucket_sets)),
        ("unsupported_architecture", ctx.hw_arch.upper() not in _SUPPORTED_ARCHES),
    ):
        if active:
            gaps.append(CapabilityGap(issue, "STACK_POLICY_UNSUPPORTED", "framework_shipping", STACK_ID,
                                      ctx.stack_revision, "capture", issue, phase=ctx.phase, role=ctx.role, hw_arch=ctx.hw_arch))
    if not gaps:
        dispositions.append(PolicyDisposition("capture", "applied", "capture_policy_qualified",
                                              "stack_default" if default_capture else "explicit_caller"))
    overrides = tuple((f"capture.{phase}", mode) for phase, mode in modes)
    def gap_key(gap: CapabilityGap) -> tuple[int, str, str, str, str, str]:
        return (0 if gap.gap_id.startswith("MX-") else 1,
                gap.gap_id, gap.feature_or_knob, gap.stack_id, gap.reason, gap.remediation)

    return AscendQualifiedPolicy(not gaps, canonical_sha256((policy, modes)), overrides,
                                 tuple(dispositions), tuple(sorted(gaps, key=gap_key)),
                                 policy, modes, canonical_sha256(ctx))


@dataclass(frozen=True, slots=True)
class AscendDeploymentBinding(ResolvedDeploymentBinding):
    mesh_axis_sizes: tuple[tuple[str, int], ...] = ()
    policy_sha256: str = ""
    force_eplb: bool = False
    sequence_parallel: bool = False
    eplb: bool = False
    kv_quant_format_id: str = "BF16"
    speculative_method: str = "none"
    speculative_tokens: int = 0
    verify_stride: int = 1
    draft_checkpoint_ref: str = ""
    checkpoint_ref: str = ""
    weight_format: str = "BF16"
    max_model_len: int = 32768
    host: str = ""
    port: int = 0
    kv_connector: str = ""

    def canonical_fields(self, encode: CanonicalFieldEncoder[_CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "abi_pins": encode(self.abi_pins),
            "binding_sha256": encode(self.binding_sha256),
            "capture_domains": encode(self.capture_domains),
            "capture_mode_by_phase": encode(self.capture_mode_by_phase),
            "checkpoint_ref": encode(self.checkpoint_ref),
            "draft_checkpoint_ref": encode(self.draft_checkpoint_ref),
            "eplb": encode(self.eplb),
            "force_eplb": encode(self.force_eplb),
            "hccl_expansion_by_comm": encode(self.hccl_expansion_by_comm),
            "host": encode(self.host),
            "hw_arch": encode(self.hw_arch),
            "kv_connector": encode(self.kv_connector),
            "kv_quant_format_id": encode(self.kv_quant_format_id),
            "kv_transfer_protocol": encode(self.kv_transfer_protocol),
            "max_model_len": encode(self.max_model_len),
            "mesh_axis_sizes": encode(self.mesh_axis_sizes),
            "operating_batch_size": encode(self.operating_batch_size),
            "ordered_ranks": encode(self.ordered_ranks),
            "placement_sha256": encode(self.placement_sha256),
            "policy_sha256": encode(self.policy_sha256),
            "port": encode(self.port),
            "proxy_router_affinity": encode(self.proxy_router_affinity),
            "rank_nodes": encode(self.rank_nodes),
            "role": encode(self.role),
            "schema_version": encode(self.schema_version),
            "sequence_parallel": encode(self.sequence_parallel),
            "speculative_method": encode(self.speculative_method),
            "speculative_tokens": encode(self.speculative_tokens),
            "stack_id": encode(self.stack_id),
            "stack_revision": encode(self.stack_revision),
            "verify_stride": encode(self.verify_stride),
            "weight_format": encode(self.weight_format),
        }


def resolve_deployment_binding(qualified: QualifiedPolicy, ctx: QualificationContext) -> ResolvedDeploymentBinding:
    if not isinstance(qualified, AscendQualifiedPolicy) or qualified.context_sha256 != canonical_sha256(ctx):
        raise ModelingError("deployment_binding_qualification_context_mismatch")
    if not qualified.eligible_for_shipping:
        raise ModelingError("deployment_binding_policy_ineligible")
    policy = qualified.policy
    arch = ctx.hw_arch.upper()
    facts = dict(ctx.model_facts)
    batch = int(facts.get("operating_batch_size", 1))
    axes = dict(ctx.mesh_axis_sizes)
    ranks_total = prod(axes.get(axis, 1) for axis in ("tp", "dp", "pp", "pcp"))
    first_rank = int(facts.get("first_rank", 0))
    if batch < 1 or first_rank < 0 or any(size < 1 for size in axes.values()) or len(axes) != len(ctx.mesh_axis_sizes):
        raise ModelingError("deployment_binding_invalid_geometry")
    buckets = tuple(ResolvedCaptureDomainBinding(
        bucket.domain, bucket.units, bucket.buckets,
        tuple(tuple((dim.axis.value, dim.extent) for dim in shape.dimensions) for shape in bucket.shape_signature_buckets),
        bucket.verify_stride, policy.capture.fallback_mode,
    ) for bucket in policy.capture.bucket_sets)
    if not buckets and next((mode for phase, mode in reversed(qualified.capture_modes) if phase == "decode"), "") == "full" and ctx.role != "pd_prefill":
        stride = policy.speculative.verify_query_tokens
        buckets = (ResolvedCaptureDomainBinding("decode_requests", "requests", (batch,), verify_stride=stride),)
    pins = tuple((group, symbol) for group, symbol in _FUSIONS
                 if group in policy.fusions.enabled_passes and symbol in ctx.available_abi_symbols)
    binding = AscendDeploymentBinding(
        "", STACK_ID, ctx.stack_revision, ctx.role, arch,
        (("process", "CCU_SCHED" if arch == "A5" else "AIV"),), qualified.capture_modes, buckets,
        tuple(range(first_rank, first_rank + ranks_total)), canonical_sha256((policy.sharding, ctx.mesh_axis_sizes)),
        policy.kv_cache.kv_transfer.protocol,
        "round_robin" if ctx.role in {"pd_prefill", "pd_decode"} else "none", pins, batch,
        mesh_axis_sizes=ctx.mesh_axis_sizes, policy_sha256=qualified.effective_policy_sha256,
        force_eplb=bool(facts.get("force_eplb")), sequence_parallel=policy.sequence_parallel.enabled,
        eplb=policy.expert_placement.enable_dynamic_rebalance, kv_quant_format_id=policy.kv_cache.kv_quant_format_id,
        speculative_method=policy.speculative.method, speculative_tokens=policy.speculative.num_speculative_tokens,
        verify_stride=policy.speculative.verify_query_tokens,
        draft_checkpoint_ref=str(facts.get("draft_checkpoint_ref", "")),
        checkpoint_ref=str(facts.get("checkpoint_ref", "")), weight_format=str(facts.get("weight_format", "BF16")),
        max_model_len=int(facts.get("max_model_len", 32768)), host=str(facts.get("host", "")),
        port=int(facts.get("port", 0)), kv_connector=str(facts.get("kv_connector", "")),
    )
    return replace(binding, binding_sha256=canonical_sha256(binding))
