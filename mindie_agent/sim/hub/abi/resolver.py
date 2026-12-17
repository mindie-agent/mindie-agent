# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable ABI capability resolver and declarative launch-port binding.

[Role]
  Implement ``DefaultAbiCapabilityResolver`` (shipping snapshot resolution,
  ideal hardware-envelope resolution, and SuperKernel region admission) backed
  by declarative rule tables and port projections.
[Invariants]
  Fail-closed admission against sealed ``CannAbiSnapshot`` rows; zero silent
  fallbacks; zero internal private sibling imports; strictly Layer 3 acyclic.
[Timeouts & Locks]
  Pure in-memory lookup and signature verification; no I/O or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input graphs, snapshots, or registries.
"""

from dataclasses import replace
from enum import StrEnum
from math import isfinite
from re import error as RegexError
from re import fullmatch
from types import MappingProxyType
from typing import NoReturn

from mindie_agent.contracts.abi_invocation import AbiEcosystem
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_API_BACKEND, CANN_CALL_NAMESPACE
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends.abi_registry import (
    default_abi_registry,
    resolve_entry_core_type,
    resolve_entry_launch_ports,
)
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPort,
    DeclaredLaunchPortContract,
    SortedLabels,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import (
    NO_FEATURE_PLAN,
    AbiCapabilityResolver,
    CannAbiSnapshot,
    LayerQuantBinding,
    LeafFamilyRegistry,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    StackBindingPolicy,
    validate_executable_abi,
)
from mindie_agent.sim.ir.leaf_specs import SpecializedVectorAbi
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    SuperKernelRegionSpec,
    routed_activation_dtype,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.abi import (
    AbiQueryKey,
    ProbedAbiEntry,
    resolve_l1_backend_kind,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.stack_contracts import ManifestBinding, StackTrack

from .port_projection import project_caller_query
from .rule_engine import (
    apply_comm_modes,
    binding_for,
    catalog_candidate,
    resolve_kernel_expansion,
    select_candidates,
    select_ideal_primitive,
    select_pin,
)
from .signatures import (
    affine_copy_binding,
    gelu_binding,
    ideal_ports_match,
    kda_commit_binding,
    shared_int32_matmul,
    shared_swiglu_signature,
    source_vector_binding,
)
from .spec_loader import FEATURE_BY_IMPLEMENTATION, KNOWN_ABIS, SPEC
from .types import (
    ABI_BACKEND_BY_LAUNCH,
    ARCH22,
    NATIVE_MX_DTYPES,
    NORM_QUANT_KINDS,
    QFA_PROVIDER,
    SUPERKERNEL_FAMILY,
    SUPERKERNEL_MOTIFS,
    AbiCallContext,
    AbiCompileKey,
    AbiDescriptor,
    BindingOrigin,
    LaunchPath,
    SuperKernelAbiBinding,
    SuperKernelCore,
    collective_rank_count,
    deferred_primitive,
    has_metadata_input,
    is_dcci_primitive,
    is_superkernel_primitive,
    release_for,
    resolve_abi_registry,
    source_ref_for,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)


class _BindingSource(StrEnum):
    CALLER = "caller"
    STACK_POLICY = "stack_policy"
    AUTO_DEFAULT = "auto_default"


_ARITY_3 = 3
_ARITY_4 = 4


def _op_semantic_cache_key(op: LogicalOpNode) -> str:
    low, rec, pw, moe = op.execution.lowering, op.execution.recurrent, op.execution.pointwise, op.execution.moe
    sh = op.sharding
    sem = op.semantics.value if op.semantics.present else None
    vec_sig = (
        ",".join(
            f"{t.kind}:{t.operation}:{''.join('T' if isinstance(arg, str) else 'S' for arg in t.operands)}"
            for t in sem.terms
        )
        if isinstance(sem, VectorSemantics)
        else type(sem).__name__ if sem is not None else ""
    )
    ns_name = low.native_source.value.name if low.native_source.present else ""
    parts = (
        low.semantic_family.value.value if low.semantic_family.present else "",
        low.linear_role.value.value if low.linear_role.present else "",
        low.kernel.value.value if low.kernel.present else "",
        low.native_kind.value.value if low.native_kind.present else "",
        ns_name,
        low.abi_id.value_or(""),
        low.implementation.value_or(""),
        low.program_kind.text_or(""),
        rec.recurrent_attention_kind.text_or(""),
        pw.hc_role.text_or(""),
        str(int(pw.vocab_mask.value_or(False))),
        pw.activation.text_or(""),
        moe.ffn_role.text_or(""),
        moe.moe_transport_kind.text_or(""),
        str(op.quant.weight_offset.value_or(0.0)),
        str(op.quant.output_format.value) if op.quant.output_format.present else "",
        op.execution.memory.storage_mode.text_or(""),
        sh.group_axis.value.value if sh.group_axis.present else "",
        sh.comm_axis.value.value if sh.comm_axis.present else "",
        str(sh.dcp_degree.value_or(0)),
        str(sh.pcp.value_or(0)),
        str(int(sh.sp.value_or(False))),
        vec_sig,
    )
    return "|".join(parts)


def _apply_launch_port_contract(
    abi: AbiDescriptor,
    call: AbiCallContext,
    row: ProbedAbiEntry,
    query: AbiQueryKey | None,
    feature_plan: Slot[ResolvedFeaturePlan],
    binding: ResolvedAbiCapability,
) -> ResolvedAbiCapability:
    declared_ct = resolve_entry_core_type(row, query.operands if query else None, query.outputs if query else None)
    if declared_ct.present:
        binding = replace(binding, declared_core_type=declared_ct)
    declared_lp = resolve_entry_launch_ports(row, query.operands if query else (), query.outputs if query else ())
    if declared_lp.present:
        lp = declared_lp.value
        if abi == SPEC.tables["static_kinds"]["add_rms_norm_bias"] and call.source.norm_has_bias.value_or(False) and len(lp.inputs) == _ARITY_3:
            lp = DeclaredLaunchPortContract((*lp.inputs, DeclaredLaunchPort("beta", "", "ND", "@cols")), lp.outputs)
        if feature_plan.present and feature_plan.value.serving.weight_nz_mode == 0:
            lp = lp.with_weight_nz(False)
        binding = replace(binding, declared_launch_ports=Slot.of(lp))
    return binding


class DefaultAbiCapabilityResolver(AbiCapabilityResolver):
    """Resolve shipping ABIs and ideal hardware primitives under their stack policy."""

    def __init__(self, *, leaf_registry: LeafFamilyRegistry | None = None) -> None:
        self._ideal_owners = None if leaf_registry is None else MappingProxyType({
            key: desc for desc in leaf_registry.descriptors() for key in desc.owned_implementation_ids
        })

    @staticmethod
    def compile_key(
        op: LogicalOpNode, quant: LayerQuantBinding, policy: StackBindingPolicy, features: Slot[ResolvedFeaturePlan],
    ) -> AbiCompileKey:
        """Identify the operator facts consumed by ABI selection within a plan."""
        layered = op.layer_idx >= 0
        stack_pin_slot = binding_for(features.value.resolved_abi_pins, op) if features.present else binding_for(policy.stack_bindings, op)
        op_key = _op_semantic_cache_key(op)
        port_sig = (
            *(t.port.value for t in op.ports.tensor_outputs),
            *(f"kv:{p.port.value}" for p in op.ports.kv_ports),
            *(f"in:{idx}:{pn}" for idx, _, pn in op.input_producers),
        )
        return (
            op.semantic_kind, op.role, layered, op_key, len(op.logical_inputs),
            has_metadata_input(op), op.logical_attrs, port_sig,
            binding_for(policy.caller_pins, op), stack_pin_slot,
            quant.activation_dtype, routed_activation_dtype(quant), quant.ffn_routed_weight, collective_rank_count(op),
        )

    def resolve_superkernel(
        self, *, region: SuperKernelRegionSpec, core_type: SuperKernelCore, hw: ResolvedHardwareEnv,
        snapshot: CannAbiSnapshot, query: AbiQueryKey,
    ) -> SuperKernelAbiBinding:
        """Admit a compiler-produced region against a device-verified bound signature."""
        symbol = region.abi_symbol
        if not region.dcci_after_kernel_end.present or not region.compiler_receipt_sha256.present:
            superkernel_capability_gap(symbol, "superkernel_compiler_dcci_evidence_required", entry="resolve_abi")
        try:
            dcci_enabled = any(fullmatch(p, symbol) for p in region.dcci_after_kernel_end.value)
        except RegexError:
            superkernel_capability_gap(symbol, "superkernel_invalid_dcci_pattern", entry="resolve_abi")
        superkernel_dcci_floor(hw, symbol, core_type, dcci_enabled=dcci_enabled)
        registry = resolve_abi_registry()
        if (hw.soc_arch != snapshot.soc_arch or hw.soc_arch not in registry.archs
                or registry.get_snapshot(hw.soc_arch).payload_sha256 != snapshot.manifest_sha256
                or symbol not in snapshot.available_symbols):
            superkernel_capability_gap(symbol, "superkernel_abi_snapshot_evidence_required", entry="resolve_abi")
        core_motif = SUPERKERNEL_MOTIFS[core_type]
        release = release_for(snapshot)
        query = replace(query, abi_id=symbol, graph_motif=core_motif, soc_arch=hw.soc_arch,
                        sku_id=hw.canonical_sku, stack_or_cann_version=release.raw_version, pr_track="shipping")
        providers = frozenset(row.optional_provider_pkg for row in snapshot.entries if row.optional_provider_pkg)
        verdict = registry.verify(query, installed_providers=providers)
        admitted = frozenset(row.entry_id for row in snapshot.entries)
        row = next((r for r in registry.lookup(symbol, hw.soc_arch)
                    if r.entry_id == verdict.matched_entry_id and r.entry_id in admitted
                    and r.graph_motif == core_motif and r.symbol_or_kernel == symbol), None)
        if verdict.status != "admitted_shipping" or row is None or row.verification_basis(release).value != "verified_shipping":
            superkernel_capability_gap(symbol, f"superkernel_verified_abi_required:{core_type}:{verdict.rejection_reason}", entry="resolve_abi")
        backend_map: dict[str, tuple[LaunchPath, AbiEcosystem]] = {
            "ascend_custom_ops": ("ascend_custom_ops", "ascendc"),
            CANN_API_BACKEND: (CANN_CALL_NAMESPACE, CANN_API_BACKEND),
        }
        resolved_be = backend_map.get(row.backend_kind)
        if resolved_be is None:
            superkernel_capability_gap(symbol, "superkernel_abi_backend_unsupported", entry="resolve_abi")
        launch, ecosystem = resolved_be
        return SuperKernelAbiBinding(
            SUPERKERNEL_FAMILY, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT,
            upstream_source_ref=source_ref_for(row), abi_id=row.abi_id, abi_verification_basis="verified_shipping",
            device_kernel_expansion=row.device_kernel_expansion, region=region, query=query, core_type=core_type,
            dcci_enabled=dcci_enabled, ecosystem=ecosystem, snapshot_sha256=snapshot.manifest_sha256,
            l1_backend=resolve_l1_backend_kind(row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=symbol),
        )

    def _resolve_ideal_abi(
        self, call: AbiCallContext, hw: ResolvedHardwareEnv, abi_query: Slot[AbiQueryKey],
    ) -> ResolvedAbiCapability:
        owners, op, seal = self._ideal_owners, call.op, hw.primitive_binding
        if owners is None:
            raise ModelingError(f"ideal_abi_leaf_registry_required:{op.op_id}")
        if (seal.mode == "disabled" or not seal.sku_id or not seal.band_entries or not seal.verified_member_hashes
                or not fullmatch(r"[0-9a-f]{64}", seal.manifest_sha256) or not seal.manifest_sha256.strip("0")
                or not hw.microarch.present or not isfinite(hw.hbm_peak_gbps) or hw.hbm_peak_gbps <= 0):
            raise ModelingError(f"ideal_abi_hardware_envelope_required:{op.op_id}:{hw.canonical_sku}")
        query = abi_query.value if abi_query.present else None
        if query is not None and (query.soc_arch != hw.soc_arch or query.sku_id != hw.canonical_sku.lower()):
            raise ModelingError(f"ideal_abi_hardware_mismatch:{op.op_id}")
        if query is not None and query.world_size > 1 and not hw.fabric.present:
            raise ModelingError(f"ideal_abi_fabric_required:{op.op_id}")
        if not (ideal_ports_match(op.logical_inputs, query.operands if query else None)
                and ideal_ports_match(op.logical_outputs, query.outputs if query else None)):
            raise ModelingError(f"ideal_abi_port_bijection_mismatch:{op.op_id}")
        pin = binding_for(call.policy.caller_pins, op)
        abi = select_ideal_primitive(call, query)
        descriptor = owners.get(abi.implementation) if abi is not None else None
        if abi is None or descriptor is None or (pin.present and pin.value not in {abi.implementation, abi.symbol, abi.cann_entry}):
            raise ModelingError(f"ideal_abi_semantic_binding_unavailable:{op.op_id}:{op.semantic_kind}:{pin.value_or('')}")
        flags = call.feature_plan.value.enabled_feature_ids if call.feature_plan.present else frozenset()
        binding = ResolvedAbiCapability(
            abi.implementation, abi.cann_entry or abi.symbol, True, EMPTY_SLOT, abi.launch,
            "ideal_hardware_primitive", EMPTY_SLOT, abi_id=abi.symbol,
            upstream_source_ref=f"primitive_table:{seal.sku_id}@{seal.manifest_sha256}",
            abi_verification_basis="theoretical_hardware_envelope",
            active_feature_flags=flags & descriptor.declared_feature_flags,
            l1_backend=resolve_l1_backend_kind(ABI_BACKEND_BY_LAUNCH[abi.launch], role=op.semantic_kind, symbol=abi.symbol),
        )
        return validate_executable_abi(apply_comm_modes(call, binding), allow_ideal=True)

    def resolve_abi(
        self,
        *,
        logical_op: LogicalOpNode,
        hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding,
        requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
        abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        """Resolve and verify one logical operator's executable ABI binding."""
        features = feature_plan.value if feature_plan.present else None
        ideal = stack_policy.stack_id == StackReleasePin.IDEAL_TARGET.value
        env = hw.runtime_env.value if hw.runtime_env.present else None
        providers = frozenset(env.installed_providers) if env is not None else frozenset()
        call = AbiCallContext(
            logical_op, hw.soc_arch, quant_binding, requested_layout.upper(), stack_policy,
            feature_plan, providers, hw.microarch.value.aic_count if hw.microarch.present else 0,
        )
        low = logical_op.execution.lowering
        selectors = (
            logical_op.semantic_kind,
            low.semantic_family.value.value if low.semantic_family.present else "",
            low.implementation.value_or(""),
            low.kernel.value.value if low.kernel.present else "",
            low.abi_id.value_or(""),
            low.native_source.value.symbol if low.native_source.present else "",
            call.native_kind,
            abi_query.value.abi_id if abi_query.present else "",
            binding_for(stack_policy.caller_pins, logical_op).value_or(""),
            (binding_for(features.resolved_abi_pins, logical_op) if features else binding_for(stack_policy.stack_bindings, logical_op)).value_or(""),
        )
        if primitive := next((s for s in selectors if is_superkernel_primitive(s) or is_dcci_primitive(s)), ""):
            superkernel_capability_gap(primitive, "superkernel_region_evidence_required", entry="resolve_abi")
        if primitive := next((s for s in selectors if deferred_primitive(s)), ""):
            reason = f"Unsupported capability: {primitive} is not modeled in the current simulator"
            gap = CapabilityGap(
                f"simulation:{primitive}", "SIM_CAPABILITY_GAP_V021", "simulation", "sim_core",
                stack_policy.stack_id if ideal else release_for(cann_abi_snapshot).raw_version, primitive, reason,
                hw_arch=hw.soc_arch,
            )
            raise UnmodeledCapabilityError(
                capability=primitive, entry="resolve_abi", code=gap.code, message=gap.reason,
                blockers=({
                    "gap_id": gap.gap_id, "code": gap.code, "gap_scope": gap.gap_scope, "stack_id": gap.stack_id,
                    "stack_revision": gap.stack_revision, "feature_or_knob": gap.feature_or_knob, "reason": gap.reason,
                    "severity": gap.severity, "blocking_shipping": gap.blocking_shipping, "phase": gap.phase,
                    "role": gap.role, "hw_arch": gap.hw_arch, "remediation": gap.remediation,
                },),
            )
        if ideal:
            return self._resolve_ideal_abi(call, hw, abi_query)

        snapshot, reasons = cann_abi_snapshot, []
        if hw.soc_arch != snapshot.soc_arch:
            reasons.append(f"snapshot_arch_mismatch:{snapshot.soc_arch}!={hw.soc_arch}")
            snapshot = replace(snapshot, available_symbols=SortedLabels(), entries=())
        registry, release = default_abi_registry(), release_for(snapshot)
        if env is not None and (release < env.cann_version or env.cann_version < release):
            raise ModelingError(f"snapshot_runtime_cann_version_mismatch:{release.raw_version}:{env.cann_version.raw_version}")
        track: StackTrack = features.feature_track if features else "shipping"
        enabled_ids = features.enabled_feature_ids if features else frozenset()
        enabled_passes = abi_query.value.enabled_stack_passes if abi_query.present else frozenset()
        if features:
            enabled_passes |= frozenset(features.fusions.enabled_passes) | ({"norm_quant_fusion"} if features.fusions.add_rmsnorm_quant else frozenset())
        if track != "eager" and stack_policy.stack_id != "raw-eager" and logical_op.semantic_kind in NORM_QUANT_KINDS:
            enabled_passes |= {"norm_quant_fusion"}

        candidates, rejection = select_candidates(call, abi_query)
        if logical_op.semantic_kind == "gated_rmsnorm" and not rejection:
            gdn_norm_gate = SPEC.desc("gdn_norm_gate")
            kda_norm_gate = SPEC.desc("kda_norm_gate")
            rec_kind = call.abi.recurrent_attention_kind.text_or("") or logical_op.execution.recurrent.recurrent_attention_kind.text_or("")
            if rec_kind == "gdn" or call.native_kind == gdn_norm_gate.symbol:
                candidates = (gdn_norm_gate,)
            elif rec_kind == "kda" or call.native_kind == kda_norm_gate.symbol:
                candidates = (kda_norm_gate,)
        boundary = call.swiglu_boundary
        contracted = (logical_op.semantic_kind == "megamoe" or boundary.present
                      or SPEC.desc("swiglu_quantize") in candidates or SPEC.desc("swiglu_group_quant") in candidates)
        admitted_entries = frozenset(e.entry_id for e in snapshot.entries)
        static = SPEC.tables["static_kinds"]

        def rows_for(symbol: str) -> tuple[ProbedAbiEntry, ...]:
            if symbol not in snapshot.available_symbols:
                return ()
            return tuple(
                r for r in registry.lookup(symbol, hw.soc_arch)
                if r.entry_id in admitted_entries and r.supports_cann_version(release)
                and (not r.optional_provider_pkg.present or r.optional_provider_pkg.value in providers)
                and (r.upstream_track == "merged" or (track in {"proposed", "target"} and r.required_mechanism_id in enabled_ids))
            )

        def bind(abi: AbiDescriptor, source: _BindingSource, pin: str = "") -> Slot[ResolvedAbiCapability]:
            origin: BindingOrigin = source.value
            if abi in {SPEC.desc("affine_slice"), SPEC.desc("affine_contiguous")}:
                res = affine_copy_binding(abi, abi_query, snapshot, origin)
                if not res.present:
                    reasons.append(f"{abi.symbol}:affine_copy_signature_unsupported")
                return res
            if abi == SPEC.desc("gelu"):
                res = gelu_binding(abi_query, snapshot, origin, text_geglu=call.op.semantics.present and isinstance(call.op.semantics.value, VectorSemantics))
                if not res.present:
                    reasons.append(f"{abi.symbol}:gelu_signature_unsupported")
                return res
            if source is _BindingSource.AUTO_DEFAULT and (abi in SPEC.tp_qk_norm_set or abi in SPEC.router_native_set):
                res = source_vector_binding(abi, call, abi_query, snapshot)
                if not res.present:
                    reasons.append(f"{abi.symbol}:source_vector_signature_unsupported")
                return res
            if source is _BindingSource.AUTO_DEFAULT and abi in SPEC.declared_triton_set:
                return Slot.of(ResolvedAbiCapability(
                    abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, origin, EMPTY_SLOT,
                    upstream_source_ref=abi.source, abi_verification_basis="caller_unverified",
                    device_kernel_expansion=(abi.symbol,) if abi.symbol == "muls_add_kernel" else (),
                    l1_backend=resolve_l1_backend_kind(ABI_BACKEND_BY_LAUNCH[abi.launch], symbol=abi.symbol),
                ))
            rows, lookup_symbol = rows_for(abi.symbol), abi.symbol
            if (abi.symbol == "_commit_kda_state_kernel"
                    and logical_op.execution.recurrent.state_contract == Slot.of("commit")):
                if not rows or not abi_query.present:
                    reasons.append("kda_commit_caller_and_device_entry_required")
                    return EMPTY_SLOT
                result = kda_commit_binding(call, abi_query.value, snapshot, origin)
                if not result.present:
                    reasons.append("kda_commit_record_signature_unsupported")
                return result
            if not rows and abi.symbol == cann_symbols.AddRmsNorm:
                lookup_symbol = static["add_rmsnorm"].symbol
                rows = tuple(r for r in rows_for(lookup_symbol) if "AddRmsNorm" in r.device_kernel_expansion)
            rows = tuple(r for r in rows if pin in (r.abi_id, r.symbol_or_kernel)) or rows
            reason = f"symbol_unavailable:{abi.symbol}"
            if boundary.text_or() == "shared_dequant" and (not abi_query.present or not shared_swiglu_signature(abi_query.value)):
                reasons.append("shared_dequant_swiglu_quant_signature_unsupported")
                return EMPTY_SLOT
            if rows and abi == SPEC.desc("quant_matrix") and boundary.text_or() == "shared_accumulator":
                supply = shared_int32_matmul(abi_query.value, snapshot, rows, origin) if abi_query.present else EMPTY_SLOT
                if not supply.present:
                    reasons.append("shared_gate_up_int32_signature_unsupported")
                return supply
            query = project_caller_query(call, abi, abi_query.value) if abi_query.present else None
            dtypes = {call.op.logical_attrs.weight_dtype.value.value if call.op.logical_attrs.weight_dtype.present else ""}
            if query is not None:
                dtypes.update(p.dtype for p in (*query.operands, *query.outputs))
            if hw.soc_arch in ARCH22 and (dtypes & NATIVE_MX_DTYPES or abi.symbol == QFA_PROVIDER):
                rows, reason = (), "unsupported_hardware_precision"
            auto_exempt = source is _BindingSource.AUTO_DEFAULT and abi in {static[SpecializedVectorAbi.UNIT_OFFSET_RMS.value], static["moe_gating_topk_hash"]}
            if rows and not abi_query.present and (
                source is _BindingSource.CALLER or abi in SPEC.offload_abis or abi.symbol == SpecializedVectorAbi.ENGRAM_INT8_LOOKUP
                or (not auto_exempt and any(r.abi_id in SPEC.catalog_aliases for r in rows))
            ):
                rows, reason = (), "caller_abi_query_required"
            if rows and query is not None:
                query = replace(
                    query, abi_id=lookup_symbol, soc_arch=hw.soc_arch, sku_id=hw.canonical_sku,
                    stack_or_cann_version=release.raw_version, pr_track="shipping" if track == "eager" else track,
                    enabled_stack_passes=enabled_passes,
                )
                verdict = registry.verify(
                    query, installed_providers=providers, manifest_bindings=manifest_bindings,
                    entry_ids=frozenset(r.entry_id for r in rows),
                )
                rows = tuple(r for r in rows if r.entry_id == verdict.matched_entry_id) if verdict.status in {"admitted_shipping", "admitted_proposed_pr"} else ()
                reason = verdict.rejection_reason or "entry_outside_snapshot"
            if rows:
                verified_ports = abi_query.present and not (
                    abi in {SPEC.desc("paired_float_attention"), SPEC.desc("paired_quant_attention")} and query is not None and len(query.operands) == _ARITY_4
                )
                binding = abi.binding(origin, Slot.of(" -> ".join(reasons)) if reasons else Slot(), snapshot, rows[0], verified_ports=verified_ports)
                binding = _apply_launch_port_contract(abi, call, rows[0], query, feature_plan, binding)
                if (exp := resolve_kernel_expansion(abi, call, query)) is not None:
                    binding = replace(binding, device_kernel_expansion=exp)
                feat = FEATURE_BY_IMPLEMENTATION.get(abi.implementation)
                flags = enabled_ids & ({feat, rows[0].required_mechanism_id} if feat is not None else {rows[0].required_mechanism_id})
                binding = apply_comm_modes(call, replace(binding, active_feature_flags=SortedLabels(flags)))
                if env is not None and (abi.launch == "hccl" or binding.comm_quant_mode.present or binding.fused_mc2_mode):
                    binding = replace(binding, hccl_expansion_mode=Slot.of(env.hccl_op_expansion_mode))
                try:
                    return Slot.of(validate_executable_abi(binding))
                except ValueError as exc:
                    reason = str(exc)
            reasons.append(f"{abi.implementation}:{reason}")
            return Slot()

        def reject(code: str, selector: str) -> NoReturn:
            failure = " -> ".join(reasons or ["no_native_binding"])
            raise UnmodeledCapabilityError(
                capability=logical_op.semantic_kind, entry="resolve_abi", code=code,
                message=f"{code}:{logical_op.op_id}:{selector}:{failure}",
                blockers=tuple({"reason": r} for r in reasons), minimal_replay_input={
                    "selector": selector, "soc_arch": hw.soc_arch,
                    "cann_version": release.raw_version, "query": repr(abi_query.value if abi_query.present else None),
                },
            )

        caller_binding = binding_for(stack_policy.caller_pins, logical_op)
        if caller_binding.present:
            caller_pin = caller_binding.value
            abi = select_pin(candidates if contracted else (*candidates, *KNOWN_ABIS), caller_pin, rows_for)
            if abi is None and not contracted:
                abi = cat.value if (cat := catalog_candidate(caller_pin, rows_for(caller_pin))).present else None
            if abi is not None and (bound := bind(abi, _BindingSource.CALLER, caller_pin)).present:
                return bound.value
            if abi is None:
                reasons.append(f"symbol_unavailable:{caller_pin}")
            if rejection:
                reasons.append(rejection)
            reject("caller_abi_unavailable", caller_pin)

        if stack_policy.stack_id == "raw-eager" or track == "eager":
            reasons.append("raw-eager:stack_defaults_disabled")
        elif (stack_binding := (binding_for(features.resolved_abi_pins, logical_op) if features else binding_for(stack_policy.stack_bindings, logical_op))).present:
            stack_pin = stack_binding.value
            abi = select_pin(candidates, stack_pin, rows_for)
            if abi is None and not contracted and not rejection:
                stack_rows = rows_for(stack_pin)
                if not candidates or any(r.abi_id in SPEC.catalog_aliases for r in stack_rows):
                    abi = cat.value if (cat := catalog_candidate(stack_pin, stack_rows)).present else None
            if abi is not None and (bound := bind(abi, _BindingSource.STACK_POLICY, stack_pin)).present:
                return bound.value
            reasons.append(f"{stack_pin}:stack_binding_unavailable_or_ineligible")

        if rejection:
            reasons.append(rejection)
        if abi_query.present and not rejection and not contracted and abi_query.value.abi_id in SPEC.catalog_aliases:
            req = abi_query.value.abi_id
            candidates = (*catalog_candidate(req, rows_for(req)).entries, *candidates)
        if not candidates and not rejection and not contracted:
            candidates = catalog_candidate(logical_op.semantic_kind, rows_for(logical_op.semantic_kind)).entries
        if not candidates and not rejection and not contracted and low.native_implementation.present and abi_query.present:
            declared = low.native_implementation.value.abi_id
            if declared == Slot.of(cann_symbols.GenericBlockSparseAttention) and declared.value == abi_query.value.abi_id:
                candidates = catalog_candidate(declared.value, rows_for(declared.value)).entries
        for candidate in candidates:
            if (bound := bind(candidate, _BindingSource.AUTO_DEFAULT)).present:
                return replace(bound.value, fallback_reason=Slot.of(" -> ".join((*reasons, candidate.implementation)))) if reasons else bound.value
        reject("executable_abi_unavailable", logical_op.semantic_kind)
