# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical mHC boundary fusion/overlap and attention/recurrent lowering passes.

[Role]
  Rewrite semantic operator DAGs for mHC sublayer boundary fusion and stream
  overlap, QKV RMSNorm+MRoPE split fusion, in-kernel KDA L2Norm, and GDN BA
  projection overlap.

[Invariants]
  * Every pass preserves total mathematical FLOPs and non-eliminated external
    HBM bytes; only genuinely fused intermediate HBM round-trips and launches
    disappear.
  * Secondary-stream placement (``mhc_aux``, ``gdn_proj_aux``) never deletes
    work; ``Engine`` arbitrates shared AIC/AIV/HBM contention dynamically.
  * Passes match structural operator families, recipes, and dependency edges,
    never model-name strings.

[Timeouts & Locks]
  Linear O(|V| + |E|) passes over one active layer graph; no I/O or locks.

[Side-Effect Policy]
  Pure functional transforms returning new immutable ``OpSpec`` sequences.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, dtype_flop_entries
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec, MhcParams
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import FusionPhaseDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.physical_plan import HC_POST_FUSED, HC_PRE_FUSED, hc_pre_arithmetic
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonValue, project_json
from mindie_agent.sim.schema.operators import OpSpec, replace_input_ports

from .fusion_regions import fold_fusion_execution
from .fusion_regions import fold_region_metadata as _fold_legacy_region
from .program.implementation_audit import input_ports
from .structure_groups import declared_group_outputs
from .values.rewrite import rewire_value_graph
from .values.typed import LoweringValue, produced_values
from .values.uses import consumer_index

MHC_DEFAULT_CUTOFF_ROWS = 72
LOWRANK_HC_DEFAULT_MULT = 4
NO_PORTS: Mapping[str, str | dict[str, str]] = MappingProxyType({})
COEFFICIENT_FUSION_RECIPE = "hc_coefficients_fused"
COEFFICIENT_FUSION_DTYPE = "fp32"
HC_SCALE_PARAMETERS = 3
#: Declared native output ports of ``split_qkv_rmsnorm_mrope``.
QKV_PORTS = ("query", "key", "value", "gate")


def users_map(ops: Iterable[OpSpec]) -> defaultdict[str, list[str]]:
    users = defaultdict(list)
    for op in ops:
        for dep in op.deps:
            users[dep].append(op.op_id)
    return users


def merge_meta(
    *ops: OpSpec, primary_anchor_id: str | None = None,
    output_port_aliases: Mapping[str, JsonValue] | None = None,
    extra: Sequence[tuple[str, JsonValue]] | Mapping[str, JsonValue] = (),
) -> tuple[tuple[str, JsonValue], ...]:
    return tuple((key, project_json(value)) for key, value in _fold_legacy_region(
        ops, primary_anchor_id=primary_anchor_id, output_port_aliases=output_port_aliases, extra=extra,
    ))


def _rewire_replacements_scoped(
    ops: Sequence[OpSpec],
    *,
    replacements: Mapping[str, OpSpec],
    aliases: Mapping[str, str],
    removed: set[str],
    ports: Mapping[str, str | dict[str, str]],
) -> list[OpSpec]:
    """Rewire replacements while computing ``produced_values`` only for affected ops."""
    affected_ids = set(replacements) | set(removed)
    relevant_ids = affected_ids | set(aliases)
    values_by_id = {}
    for candidate in ops:
        if candidate.op_id not in relevant_ids:
            continue
        try:
            values_by_id[candidate.op_id] = produced_values(candidate)
        except ModelingError:
            values_by_id[candidate.op_id] = ()
    fused_values_cache: dict[str, dict[str | int, LoweringValue]] = {}
    port_map: dict[tuple[str, str | int], tuple[str, str | int, LoweringValue]] = {}
    for old_id in affected_ids:
        fused = replacements.get(old_id)
        if fused is None and old_id in aliases:
            fused = replacements.get(aliases[old_id])
        if fused is None:
            continue
        fused_values = fused_values_cache.get(fused.op_id)
        if fused_values is None:
            fused_values = {
                value["output"]: value for value in produced_values(fused)
            }
            fused_values_cache[fused.op_id] = fused_values
        requested = ports.get(old_id)
        for value in values_by_id.get(old_id, ()):
            if isinstance(requested, dict):
                output = value["output"]
                target_name: str | int = requested.get(output, output) if isinstance(output, str) else output
            else:
                target_name = requested or value["output"]
            target = fused_values.get(target_name)
            if target is not None:
                port_map[(old_id, value["output"])] = (
                    fused.op_id, target["output"], target,
                )
    return rewire_value_graph(
        ops, replacements=replacements, aliases=aliases,
        removed=set(removed), port_map=port_map, values_by_id=values_by_id,
    )


def fuse_native_hyper_connections(
    ops: tuple[OpSpec, ...], sinkhorn_iters: Mapping[int, int],
) -> tuple[OpSpec, ...]:
    """Contract the closed HcPre region and bind both coefficients to HcPost."""
    by_id, consumers = consumer_index(ops)
    control_sources = {edge.predecessor.value for op in ops for edge in op.ports.control_edges.value_or(())}
    replacements: dict[str, OpSpec] = {}
    aliases: dict[str, str] = {}
    ports: dict[str, str | dict[str, str]] = {}
    for mix in ops:
        if (mix.recipe != "hc_pre_mix" or mix.dtype != "bf16" or mix.layer not in sinkhorn_iters
                or mix.phase.startswith("draft")):
            continue
        declaration = next((group for group in mix.execution.lowering.structure_subgraphs
                            if group.role.text_or("") == "hc_pre"), None)
        if declaration is None or any(member.value not in by_id for member in declaration.member_ids):
            continue
        members = tuple(by_id[member.value] for member in declaration.member_ids)
        if tuple(op.recipe for op in members) != (
            "hc_values_fp32", "hc_projection", "hc_inverse_rms", "hc_normalize_scale_bias_gate",
            "hc_sinkhorn", "hc_pre_mix",
        ):
            continue
        values, project, inverse_rms, affine, sinkhorn, _ = members
        constituents = {op.op_id for op in members}
        post_ids = {op.op_id for _, op in consumers.get(sinkhorn.op_id, ())} - constituents
        if len(post_ids) != 1 or len(values.deps) != 1 or len(project.local_shape) != 3:
            continue
        post = by_id[next(iter(post_ids))]
        residual, = values.deps
        if (post.recipe != "hc_post_mix" or post.dtype != mix.dtype or len(post.deps) != 3
                or post.deps[1] != residual or post.deps[2] != sinkhorn.op_id
                or tuple(port.port.value for port in post.ports.input_bindings.value_or(())
                         if port.producer.value == sinkhorn.op_id) != ("post", "comb")
                or mix.deps != (residual, sinkhorn.op_id)
                or (project.deps, inverse_rms.deps, affine.deps, sinkhorn.deps) != (
                    (values.op_id,), (values.op_id,), (project.op_id, inverse_rms.op_id), (affine.op_id,),
                )
                or any(user.op_id not in constituents for op in members[:-2]
                       for _, user in consumers.get(op.op_id, ()))
                or any(op.plan_required or op.source_boundary or op.link_bytes
                       or op.ports.published_call_output.present or op.ports.component_exit.value_or(False)
                       or op.ports.control_edges.present or op.op_id in control_sources for op in members[:-1])
                or any((op.stage, op.phase, op.stream, op.capture_replay.segment) !=
                       (mix.stage, mix.phase, mix.stream, mix.capture_replay.segment)
                       or op.capture_replay.graph_captured != mix.capture_replay.graph_captured for op in members)):
            continue
        rows, mixed, expanded = project.local_shape
        pointwise = post.execution.pointwise
        hidden = pointwise.hidden_size.value_or(0)
        branches = pointwise.hc_mult.value_or(0)
        if (not rows or not hidden or not branches or expanded != hidden * branches or mixed != (2 + branches) * branches
                or post.local_shape != (rows, expanded)):
            continue
        post_shape, comb_shape = (rows, branches), (rows, branches, branches)
        coefficient_bytes = (math.prod(post_shape) + math.prod(comb_shape)) * dtype_bytes("fp32")
        read = rows * expanded * dtype_bytes(mix.dtype)
        read += (mixed * expanded + mixed + HC_SCALE_PARAMETERS) * dtype_bytes("fp32")
        write = mix.mte3_bytes + coefficient_bytes
        execution = fold_fusion_execution(mix, members, implementation=HC_PRE_FUSED)
        kernel = HyperConnKernelSpec(
            variant="mhc_fused_native", tokens=rows, hidden_size=hidden, dtype=parse_dtype_code(mix.dtype),
            mhc=Slot.of(MhcParams(branches, mixed, sinkhorn_iters[mix.layer])),
        )
        projection, coefficients, mixing = hc_pre_arithmetic(kernel)
        replacements[mix.op_id] = replace(
            mix, recipe=HC_PRE_FUSED, deps=(residual,), returns=("post", "comb"),
            flops=projection, matrix_flops_typed=project.matrix_flops_typed,
            vector_ops=coefficients + mixing,
            hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write,
            ports=replace(mix.ports, input_bindings=Slot.of(tuple(
                port for port in values.ports.input_bindings.value_or((PortBindingRecord(NodeId(residual), PortName("output")),))
                if port.producer.value == residual
            )), tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode(mix.dtype)), Slot.of((rows, hidden))),
                TensorGeometry(PortName("post"), Slot.of(DTypeCode.FP32), Slot.of(post_shape)),
                TensorGeometry(PortName("comb"), Slot.of(DTypeCode.FP32), Slot.of(comb_shape)),
            )),
            execution=replace(execution, kernels=Slot.of(replace(
                execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(kernel),
            ))),
        )
        for op in members[:-1]:
            aliases[op.op_id] = mix.op_id
        ports[sinkhorn.op_id] = {"post": "post", "comb": "comb"}
        post_ports = tuple(port for port in post.ports.input_bindings.value_or(())
                           if port.producer.value != sinkhorn.op_id)
        if not any(port.producer.value == residual for port in post_ports):
            post_ports = (*post_ports, PortBindingRecord(NodeId(residual), PortName("output")))
        replacements[post.op_id] = replace(
            post, recipe=HC_POST_FUSED,
            ports=replace(post.ports, input_bindings=Slot.of((*post_ports,
                PortBindingRecord(NodeId(sinkhorn.op_id), PortName("post")),
                PortBindingRecord(NodeId(sinkhorn.op_id), PortName("comb")),
            ))),
        )
    if not aliases:
        return ops
    return tuple(_rewire_replacements_scoped(
        ops, replacements=replacements, aliases=aliases, removed=set(aliases), ports=ports,
    ))


def mhc_boundary_fusion_overlap(ops: Sequence[OpSpec], source_dtype: str, *, max_rows: int = 0,
                                require_captured: bool = False) -> list[OpSpec]:
    """Fuse ``hc_post + hc_pre_mix + rmsnorm`` and overlap ``HcPreCoefficients``.

    Physical mechanism (vLLM-Ascend PR #22142 & #20824, ROCm vLLM #59802):
    1) Standard ``HyperConnection`` (``hc_post_mix -> hc_pre_mix -> rmsnorm``):
       * One boundary kernel produces updated multi-stream residual ``R_k`` and
         normalized sublayer input ``norm_k``, eliminating ``hc_pre_mix``'s
         ``[T, hc*H]`` HBM read and the ``[T, H]`` HBM write+read into ``norm``.
       * Coefficient chain ``hc_values_fp32 -> hc_project -> hc_inv_rms ->
         hc_affine -> hc_sinkhorn`` depends on ``R_k`` (not blocking Attention
         or MoE) and executes on ``stream="mhc_aux"`` when graph-captured,
         joining at the sublayer's ``hc_post_mix``.  When ``max_rows == 0`` the
         closed chain collapses into one resident ``hc_coefficients_fused``
         call, removing only its internal HBM round-trip and its extra launches.
    2) ``LowRankHyperConnection`` (``hc_lowrank_down_inject -> hc_silu -> hc_up``):
       * ``hc_gate_mix`` consumes gate columns from ``hc_lowrank_down_inject``
         directly so Attention/MoE starts immediately on ``main``, while
         ``hc_silu -> hc_up`` runs on ``stream="mhc_aux"`` and joins at
         ``hc_combine`` (``hc_post``). Consecutive ``hc_combine -> hc_norm``
         boundaries fuse their ``[T, hc*H]`` HBM round-trip when ``max_rows == 0``.
    """
    del source_dtype
    by_id = {op.op_id: op for op in ops}
    users = users_map(ops)
    replacements: dict[str, OpSpec] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    stream_rewrites: dict[str, str] = {}

    for op in ops:
        if op.recipe not in ("hc_pre_mix", "hc_gate_mix") or len(op.deps) != 2:
            continue
        captured = op.capture_replay.graph_captured.value_or(False)
        if require_captured and not captured:
            continue
        active_rows = op.execution.attention.query_rows.value_or(op.local_shape[0] if op.local_shape else 0)
        if max_rows > 0 and active_rows > max_rows:
            continue

        # Branch A: HyperConnection sublayer boundary
        if op.recipe == "hc_pre_mix":
            _fuse_pre_mix_boundary(
                op, by_id, users, captured, max_rows,
                replacements, removed, aliases, stream_rewrites)

        # Branch B: Qwen4Exp LowRankHyperConnection (PR #20824 + UB-resident ideal fusion)
        else:
            norm_id, up_id = op.deps[0], op.deps[1]
            hc_norm = by_id.get(norm_id)
            hc_up = by_id.get(up_id)
            hc_silu = by_id.get(hc_up.deps[0]) if hc_up and hc_up.deps else None
            hc_down = by_id.get(hc_silu.deps[0]) if hc_silu and hc_silu.deps else None
            if hc_norm is None or hc_up is None or hc_silu is None or hc_down is None:
                continue
            if (max_rows == 0
                    and _try_fuse_lowrank_hc_ideal(
                        op, hc_norm, hc_down, hc_silu, hc_up,
                        by_id=by_id, users=users,
                        replacements=replacements, removed=removed, aliases=aliases,
                    )):
                continue
            aux_stream = "mhc_aux" if captured else (op.stream or "")
            stream_rewrites[hc_silu.op_id] = aux_stream
            stream_rewrites[hc_up.op_id] = aux_stream
            # Preserve the declared ``hc_up -> hc_gate_mix`` (injection) and
            # ``hc_down -> hc_combine`` (gate-slice) data edges and byte reads
            # when placing the low-rank injection branch onto ``mhc_aux``.
            replacements[op.op_id] = replace(
                op,
                deps=(norm_id, hc_up.op_id),
            )

    if not replacements and not stream_rewrites:
        return list(ops)
    updated = [
        replace(op, stream=stream_rewrites[op.op_id])
        if op.op_id in stream_rewrites and op.op_id not in replacements else op
        for op in ops
    ]
    if not replacements:
        return updated
    full_aliases = {old: old for old in replacements}
    full_aliases.update(aliases)
    return _rewire_replacements_scoped(
        updated, replacements=replacements, aliases=full_aliases,
        removed=removed, ports=NO_PORTS,
    )


def _fuse_pre_mix_boundary(
    op: OpSpec,
    by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
    captured: bool,
    max_rows: int,
    replacements: dict[str, OpSpec],
    removed: set[str],
    aliases: dict[str, str],
    stream_rewrites: dict[str, str],
) -> None:
    ready_id, sinkhorn_id = op.deps[0], op.deps[1]
    sinkhorn = by_id.get(sinkhorn_id)
    affine = by_id.get(sinkhorn.deps[0]) if sinkhorn and sinkhorn.deps else None
    if sinkhorn is None or affine is None or len(affine.deps) < 2:
        return
    proj = by_id.get(affine.deps[0])
    inv_rms = by_id.get(affine.deps[1])
    vals = by_id.get(proj.deps[0]) if proj and proj.deps else None
    if proj is None or inv_rms is None or vals is None or vals.deps != (ready_id,):
        return

    # Decouple coefficient chain onto auxiliary stream when captured:
    # Attention/MoE input only needs collapsed pre_mix + norm; post/comb
    # coefficients are consumed at this sublayer's hc_post_mix.
    coeff_stream = "mhc_aux" if captured else (op.stream or "")
    for coeff_op in (vals, proj, inv_rms, affine, sinkhorn):
        stream_rewrites[coeff_op.op_id] = coeff_stream

    mix_users = users[op.op_id]
    norm_op = by_id.get(mix_users[0]) if len(mix_users) == 1 else None
    # The Sinkhorn pre-gates are computed from the residual that the
    # preceding ``hc_post`` produces.  A single fused node cannot both
    # produce that residual and wait for coefficients derived from it,
    # so the post boundary stays separate and the fused norm keeps the
    # coefficient producer as a real dependency.
    if (
        norm_op is not None
        and norm_op.family in {"rmsnorm", "rmsnorm_quant"}
        and norm_op.stage == op.stage
        and (norm_op.stream or "") == (op.stream or "")
    ):
        # Fuse ``hc_pre_mix + norm``; the residual producer and the
        # coefficient producer are both required inputs.
        gamma = norm_op.execution.pointwise.norm_gamma_runtime_bytes
        gamma_bytes = gamma.value_or(0.0)
        fused_read = float(op.mte2_bytes) + gamma_bytes
        fused_write = float(norm_op.mte3_bytes)
        fused_vec = float(op.vector_ops) + float(norm_op.vector_ops)
        # Only the post/comb Sinkhorn iterations overlap the sublayer;
        # the pre-gate producer (``affine``) must finish before the
        # fused norm reads its mixing gates.  When ``max_rows == 0``
        # collapses the closed chain into ``sinkhorn``, ``aliases``
        # rewires ``affine`` to that resident region automatically.
        fused_deps = tuple({dep: None for dep in (ready_id, affine.op_id)})
        fused = replace(
            norm_op,
            deps=fused_deps,
            vector_ops=fused_vec,
            mte2_bytes=fused_read,
            mte3_bytes=fused_write,
            hbm_bytes=fused_read + fused_write,
            execution=fold_fusion_execution(norm_op, (op, norm_op)),
        )
        replacements[norm_op.op_id] = fused
        removed.add(op.op_id)
        aliases[op.op_id] = norm_op.op_id

    if max_rows == 0:
        coeff_ops = (vals, proj, inv_rms, affine, sinkhorn)
        vals_users = set(users[vals.op_id])
        if (vals_users <= {proj.op_id, inv_rms.op_id}
                and {proj.op_id, inv_rms.op_id} <= vals_users
                and users[proj.op_id] == [affine.op_id]
                and users[inv_rms.op_id] == [affine.op_id]
                and users[affine.op_id] == [sinkhorn.op_id]
                and not any(item.plan_required or item.op_id in removed
                            for item in coeff_ops)):
            # One resident coefficient region: the only removable
            # traffic is the internal 3V + 2P + 2R + 2A round-trip.
            proj_weight_bytes = max(
                0.0, float(proj.mte2_bytes) - float(vals.mte3_bytes))
            affine_param_bytes = max(
                0.0, float(affine.mte2_bytes) - float(proj.mte3_bytes)
                - float(inv_rms.mte3_bytes))
            coeff_read = (float(vals.mte2_bytes) + proj_weight_bytes
                          + affine_param_bytes)
            coeff_write = float(sinkhorn.mte3_bytes)
            fused_coeff = replace(
                sinkhorn,
                deps=vals.deps,
                stream=coeff_stream,
                family=proj.family,
                recipe=COEFFICIENT_FUSION_RECIPE,
                dtype=COEFFICIENT_FUSION_DTYPE,
                returns=sinkhorn.returns,
                # The resident region keeps the projection's declared
                # matrix geometry; only its internal round-trips vanish.
                semantic_shape=proj.semantic_shape,
                local_shape=proj.local_shape,
                padded_shape=proj.padded_shape,
                launch_shape=proj.launch_shape,
                layout=proj.layout,
                flops=sum(float(item.flops) for item in coeff_ops),
                matrix_flops_typed=proj.matrix_flops_typed,
                vector_ops=sum(float(item.vector_ops)
                               for item in coeff_ops),
                mte2_bytes=coeff_read,
                mte3_bytes=coeff_write,
                hbm_bytes=coeff_read + coeff_write,
                execution=fold_fusion_execution(proj, coeff_ops, implementation=COEFFICIENT_FUSION_RECIPE),
            )
            replacements[sinkhorn.op_id] = fused_coeff
            for item in (vals, proj, inv_rms, affine):
                removed.add(item.op_id)
                aliases[item.op_id] = sinkhorn.op_id


def _merge_matrix_flops(
    left: Sequence[tuple[str, float]], right: Sequence[tuple[str, float]]
) -> tuple[tuple[str, float], ...]:
    totals: dict[str, float] = {}
    for entries in (left, right):
        for dtype, amount in (entries or ()):
            totals[str(dtype)] = totals.get(str(dtype), 0.0) + float(amount)
    return tuple(totals.items())


def _resolve_lowrank_hc_mult(hc_norm: OpSpec, hc_down: OpSpec, op: OpSpec) -> int:
    for item in (hc_down, hc_norm, op):
        declared = item.execution.pointwise.hc_mult
        if declared.present and declared.value > 0:
            return declared.value
    if (hc_norm.local_shape and op.local_shape
            and len(hc_norm.local_shape) >= 2 and len(op.local_shape) >= 2):
        hidden = int(op.local_shape[1])
        hc_dim = int(hc_norm.local_shape[1])
        if hidden > 0 and hc_dim >= hidden and hc_dim % hidden == 0:
            return hc_dim // hidden
    return LOWRANK_HC_DEFAULT_MULT


def _try_fuse_lowrank_hc_ideal(
    op: OpSpec,
    hc_norm: OpSpec,
    hc_down: OpSpec,
    hc_silu: OpSpec,
    hc_up: OpSpec,
    *,
    by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
    replacements: dict[str, OpSpec],
    removed: set[str],
    aliases: dict[str, str],
) -> bool:
    """Collapse 5-op low-rank mHC pre-sublayer chain into UB-resident Qwen4ExpGatedResidualMix."""
    chain = (hc_norm, hc_down, hc_silu, hc_up, op)
    if any(item.plan_required or item.op_id in removed for item in chain):
        return False
    if not (set(users[hc_norm.op_id]) <= {hc_down.op_id, op.op_id}
            and users[hc_silu.op_id] == [hc_up.op_id]
            and users[hc_up.op_id] == [op.op_id]):
        return False
    down_weight_read = max(0.0, float(hc_down.mte2_bytes) - float(hc_norm.mte3_bytes))
    up_weight_read = max(0.0, float(hc_up.mte2_bytes) - float(hc_silu.mte3_bytes))
    fused_read = float(hc_norm.mte2_bytes) + down_weight_read + up_weight_read
    rows = int(op.local_shape[0]) if op.local_shape else 0
    chain_ids = {item.op_id for item in chain}
    has_external_gate_consumer = any(
        user_id not in chain_ids and user_id not in removed
        for user_id in users[hc_down.op_id]
    )
    if has_external_gate_consumer:
        hc_mult = _resolve_lowrank_hc_mult(hc_norm, hc_down, op)
        if not op.dtype:
            raise ModelingError(f"lowrank_hc_dtype_required:{op.op_id}")
        gate_slice_bytes = min(
            float(hc_down.mte3_bytes),
            float(rows * hc_mult) * dtype_bytes(op.dtype),
        )
    else:
        gate_slice_bytes = 0.0
    fused_write = float(op.mte3_bytes) + gate_slice_bytes
    fused_flops = float(hc_down.flops) + float(hc_up.flops)
    fused_matrix = _merge_matrix_flops(hc_down.matrix_flops, hc_up.matrix_flops)
    fused_vec = float(hc_norm.vector_ops) + float(hc_silu.vector_ops) + float(op.vector_ops)
    replacements[op.op_id] = replace(
        op,
        deps=hc_norm.deps,
        flops=fused_flops,
        matrix_flops_typed=dtype_flop_entries(fused_matrix),
        vector_ops=fused_vec,
        mte2_bytes=fused_read,
        mte3_bytes=fused_write,
        hbm_bytes=fused_read + fused_write,
        execution=fold_fusion_execution(op, chain),
    )
    for item in (hc_norm, hc_down, hc_silu, hc_up):
        removed.add(item.op_id)
        aliases[item.op_id] = op.op_id
    return True


def _qkv_declared_outputs(members: Sequence[OpSpec], key: str) -> tuple[TensorGeometry, ...]:
    """Decode the source group's output ABI before creating the fused ports."""
    for member in members:
        for group in member.execution.lowering.structure_subgraphs:
            if group.key == key:
                outputs = declared_group_outputs(group) or member.ports.tensor_outputs
                return tuple(output for output in outputs
                             if output.port.value in QKV_PORTS and output.shape.present)
    return ()


def _qkv_source_index(
    ops: Sequence[OpSpec], group_member_ids: Mapping[str, Iterable[str]]
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Map ``consumer_op_id -> {anchor_id: used_sources}`` in one O(|ops|) pass."""
    member_to_anchors: dict[str, list[str]] = defaultdict(list)
    for anchor_id, member_ids in group_member_ids.items():
        for member_id in member_ids:
            member_to_anchors[member_id].append(anchor_id)
    consumer_sources: dict[str, dict[str, tuple[str, ...]]] = {}
    for op in ops:
        by_anchor: dict[str, list[str]] | None = None
        for entry in input_ports(op):
            source = entry.get("source_op") or entry.get("op")
            if source is None:
                continue
            anchors = member_to_anchors.get(source)
            if anchors:
                if by_anchor is None:
                    by_anchor = {}
                for anchor_id in anchors:
                    by_anchor.setdefault(anchor_id, []).append(source)
        for dep in op.deps:
            anchors = member_to_anchors.get(dep)
            if anchors:
                if by_anchor is None:
                    by_anchor = {}
                for anchor_id in anchors:
                    by_anchor.setdefault(anchor_id, []).append(dep)
        if by_anchor is not None:
            existing = consumer_sources.get(op.op_id)
            if existing is None:
                consumer_sources[op.op_id] = {
                    anchor_id: tuple({dep: None for dep in used})
                    for anchor_id, used in by_anchor.items()
                }
            else:
                for anchor_id, used in by_anchor.items():
                    existing[anchor_id] = tuple({dep: None for dep in used})
    return consumer_sources


def _qkv_port_for(op: OpSpec, source: str, member_ports: Mapping[str, str]) -> str:
    # Attention consumes the query plane; the cache store consumes key/value.
    # The fused anchor's member port is the key plane, so resolving members
    # first would mis-bind the query output to a key consumer edge.
    if op.family == "attention":
        return "query"
    if source in member_ports:
        return member_ports[source]
    return "key"


def _replace_input_ports(op: OpSpec, entries: Iterable[dict[str, str]]) -> OpSpec:
    """Single-allocation equivalent of ``set_input_ports(op, entries)``."""
    ports = tuple(
        PortBindingRecord(NodeId(entry["op"]), PortName(entry["output"]))
        for entry in entries if entry
    )
    return replace_input_ports(op, ports)


def _bind_all_qkv_output_ports(
    ops: Sequence[OpSpec],
    replacements: Mapping[str, OpSpec],
    group_member_ports: Mapping[str, Mapping[str, str]],
    consumer_sources: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> list[OpSpec]:
    """Name every fused QKV producer's consumed ports in a single O(|ops|) pass."""
    anchor_order = {
        anchor_id: idx
        for idx, (anchor_id, replacement) in enumerate(replacements.items())
        if replacement.recipe == "split_qkv_rmsnorm_mrope_fused"
    }
    if not anchor_order:
        return list(ops)
    result = []
    for op in ops:
        by_anchor = consumer_sources.get(op.op_id)
        if not by_anchor:
            result.append(op)
            continue
        matched = [
            anchor_id for anchor_id in by_anchor
            if anchor_id in anchor_order and anchor_id != op.op_id
        ]
        if not matched:
            result.append(op)
            continue
        if len(matched) > 1:
            matched.sort(key=anchor_order.__getitem__)
        matched_set = set(matched)
        existing = [
            dict(entry) for entry in input_ports(op)
            if entry.get("op") not in matched_set
        ]
        mapped = []
        for anchor_id in matched:
            member_ports = group_member_ports[anchor_id]
            anchor_mapped = []
            for source in by_anchor[anchor_id]:
                entry = {
                    "op": anchor_id,
                    "output": _qkv_port_for(op, source, member_ports),
                    "source_op": source,
                }
                if entry not in anchor_mapped:
                    anchor_mapped.append(entry)
            mapped.extend(anchor_mapped)
        result.append(_replace_input_ports(op, tuple(existing + mapped)))
    return result


def qkv_norm_rope_fusion(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Fuse ``split_qkv_rmsnorm_mrope`` (QK norm + RoPE + split copies) into 1 op."""
    del source_dtype
    by_id = {op.op_id: op for op in ops}
    groups: dict[str, list[OpSpec]] = defaultdict(list)
    for op in ops:
        for membership in op.execution.lowering.structure_subgraph_memberships:
            if membership.key.endswith(".norm_rope"):
                groups[membership.key].append(op)
    if not groups:
        return list(ops)
    replacements: dict[str, OpSpec] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    ports: dict[str, str | dict[str, str]] = {}
    group_member_ports: dict[str, dict[str, str]] = {}
    group_member_ids: dict[str, set[str]] = {}
    for key, members in groups.items():
        if len(members) < 2:
            continue
        member_ids = {m.op_id for m in members}
        anchor = members[-1]
        outputs = _qkv_declared_outputs(members, key)
        if not outputs:
            continue
        shapes = {output.port.value: output.shape.value for output in outputs}
        ext_deps = tuple({
            dep: None for m in members for dep in m.deps if dep not in member_ids
        })
        qkv_id = ext_deps[0] if ext_deps else ""
        qkv_op = by_id.get(qkv_id)
        input_read = (float(qkv_op.mte3_bytes) if qkv_op and qkv_op.mte3_bytes > 0
                      else max(float(m.mte2_bytes) for m in members))
        gamma_read = sum(m.execution.pointwise.norm_gamma_runtime_bytes.value_or(0.0) for m in members)
        total_read = input_read + gamma_read
        # All four declared outputs are written, including the normalized,
        # unrotated tails of a partial-RoPE Q/K projection.
        total_write = sum(
            math.prod(output.shape.value) * dtype_bytes(output.dtype.value.value if output.dtype.present else anchor.dtype)
            for output in outputs
        )
        total_vec = sum(float(m.vector_ops) for m in members)
        primary = shapes.get("query") or next(iter(shapes.values()))
        member_ports = {anchor.op_id: "key"}
        for m in members:
            source_output = m.ports.source_output.value.value if m.ports.source_output.present else ""
            if source_output in QKV_PORTS and m.op_id != anchor.op_id:
                member_ports[m.op_id] = source_output
            if m.op_id != anchor.op_id:
                removed.add(m.op_id)
                aliases[m.op_id] = anchor.op_id
        replacements[anchor.op_id] = replace(
            anchor,
            deps=ext_deps,
            family="rotary",
            recipe="split_qkv_rmsnorm_mrope_fused",
            semantic_shape=primary,
            local_shape=primary,
            padded_shape=primary,
            launch_shape=primary,
            vector_ops=total_vec,
            mte2_bytes=total_read,
            mte3_bytes=total_write,
            hbm_bytes=total_read + total_write,
            returns=tuple(name for name in shapes if name != "query"),
            execution=fold_fusion_execution(anchor, members, implementation="split_qkv_rmsnorm_mrope_fused"),
            ports=replace(
                anchor.ports, primary_output=Slot.of(PortName("query")), output_shape=Slot.of(primary),
                tensor_outputs=outputs,
                output_port_aliases=tuple(
                    TensorGeometry(PortName(name), producer=Slot.of(NodeId(source)))
                    for source, name in member_ports.items()
                ),
            ),
        )
        ports[anchor.op_id] = {"output": "key"}
        for old, name in member_ports.items():
            if old != anchor.op_id:
                ports[old] = {"output": name}
        group_member_ports[anchor.op_id] = member_ports
        group_member_ids[anchor.op_id] = member_ids
    if not replacements:
        return list(ops)
    consumer_sources = _qkv_source_index(ops, group_member_ids)
    full_aliases = {old: old for old in replacements}
    full_aliases.update(aliases)
    lowered = _rewire_replacements_scoped(
        ops, replacements=replacements, aliases=full_aliases,
        removed=removed, ports=ports,
    )
    return _bind_all_qkv_output_ports(
        lowered, replacements, group_member_ports, consumer_sources,
    )


def _with_in_kernel_l2norm(target: OpSpec, source: OpSpec, work: float) -> OpExecutionContract:
    execution = target.execution
    if execution.kernels.present and (recurrent := execution.kernels.value.recurrent).present and recurrent.value.kda.present:
        execution = replace(execution, kernels=Slot.of(replace(
            execution.kernels.value, recurrent=Slot.of(replace(recurrent.value, fused_qk_l2norm_ops=round(work))),
        )))
    phase = FusionPhaseDeclaration(
        "in_kernel_qk_l2norm", family=Slot.of(OpFamilyId(source.family)), recipe=Slot.of(source.recipe),
        source_id=Slot.of(NodeId(source.op_id)), vector_ops=Slot.of(work),
    )
    return replace(execution, fusion=replace(execution.fusion, fusion_phases=(*execution.fusion.fusion_phases, phase)))


def kda_in_kernel_l2norm(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Fold standalone ``qk_l2norm`` into KDA prefill ``chunk_products`` (PR #22048)."""
    del source_dtype
    by_id, users = {op.op_id: op for op in ops}, users_map(ops)
    replacements: dict[str, OpSpec] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    for op in ops:
        if op.recipe != "qk_l2norm":
            continue
        consumers = [by_id[u] for u in users.get(op.op_id, ()) if u in by_id]
        recurrent_families = {"recurrent_local", "recurrent_scan", "recurrent_output"}
        if not consumers or not all(c.family in recurrent_families for c in consumers):
            continue
        products = [c for c in consumers
                    if str(c.recipe).startswith("chunk_products")]
        if products and op.execution.recurrent.batch_chunk_norm.value_or(False):
            product_indices = {
                str(product.recipe)[len("chunk_products"):] for product in products
            }
            decode_scans = [
                c for c in consumers
                if str(c.recipe).startswith("recurrent_scan")
                and "_seg" not in str(c.recipe)
                and str(c.recipe)[len("recurrent_scan"):] not in product_indices
            ]
            targets = [*products, *decode_scans]
            rows = sum(target.local_shape[0] for target in targets)
            if rows:
                for target in targets:
                    share = op.vector_ops * target.local_shape[0] / rows
                    replacements[target.op_id] = replace(
                        target, vector_ops=target.vector_ops + share,
                        execution=_with_in_kernel_l2norm(target, op, share),
                    )
                removed.add(op.op_id)
                aliases[op.op_id] = op.deps[0]
            continue
        if len(products) != 1:
            continue
        first_prod = products[0]
        seq_suffix = str(first_prod.recipe)[len("chunk_products"):]
        allowed_exact = {
            f"chunk_products{seq_suffix}",
            f"recurrent_scan{seq_suffix}",
            f"recurrent_output{seq_suffix}",
            f"pcp_remote_initial_state{seq_suffix}",
        }
        seg_prefix = f"recurrent_scan{seq_suffix}_seg"
        if any(
            (str(consumer.recipe) not in allowed_exact
             and not str(consumer.recipe).startswith(seg_prefix))
            or consumer.phase != first_prod.phase
            or consumer.requests != first_prod.requests
            for consumer in consumers
        ):
            continue
        # Fold L2Norm vector ops into chunk_products0; Q and K are already read there!
        replacements[first_prod.op_id] = replace(
            first_prod,
            vector_ops=float(first_prod.vector_ops) + float(op.vector_ops),
            execution=_with_in_kernel_l2norm(first_prod, op, op.vector_ops),
        )
        removed.add(op.op_id)
        aliases[op.op_id] = op.deps[0] if op.deps else first_prod.op_id
    if not replacements:
        return list(ops)
    full_aliases = {old: old for old in replacements}
    full_aliases.update(aliases)
    return _rewire_replacements_scoped(
        ops, replacements=replacements, aliases=full_aliases,
        removed=removed, ports=NO_PORTS,
    )


def gdn_projection_overlap(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Place ``linear_beta_alpha`` on ``gdn_proj_aux`` stream during captured decode (PR #21037)."""
    del source_dtype
    result = []
    for op in ops:
        if (op.recipe == "linear_beta_alpha"
                and op.phase == "decode"
                and not op.stream
                and op.capture_replay.graph_captured.value_or(False)):
            result.append(replace(op, stream="gdn_proj_aux"))
        else:
            result.append(op)
    return result
