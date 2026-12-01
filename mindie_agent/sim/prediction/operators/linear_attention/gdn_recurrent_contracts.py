# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Versioned state contracts and value ports for GDN.

[Role] Bind state slots, tensor views and their write and publication events.
[Invariants] Only accepted checkpoints become visible. Cache gathers, local
  chunk banks, cache publishes and convolution writebacks retain their scopes.
[Timeouts & Locks] Arithmetic and metadata construction over the supplied slots.
[Side-Effect Policy] Returns contract data and leaves caller values intact.
"""
from typing import Literal, Mapping

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import StateEffect
from .gdn_domain import GDN_CHUNK64_TOKENS

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/recurrent_gated_delta_rule/op_kernel/arch35/recurrent_gated_delta_rule_arch35.h",
        source_sha256="5590f9a236f83660df7b216af2d535c4cb07a8ccd96fa07ebc6be3f78c9a03c2",
    ),
)


def _state_effect(target, action, version, condition, arbiter="", decision="",
                  **extra):
    data = StateEffect(target, action, version, condition, arbiter).to_dict()
    data["decision"] = decision
    for key, value in extra.items():
        if value is not None:
            data[key] = value
    return data


STATE_DIRECTIONS = frozenset({"token", "conv", "gather", "h", "scatter", "call", "mixed"})
STATE_TARGET_KINDS = frozenset({"recurrent", "conv", "local", "call"})
_TARGET_FIELD = {
    "recurrent": "recurrent_state",
    "conv": "conv_state",
    "local": "chunk_bank",
    "call": "final_state",
}

_SLOT_SCOPES = {"token": "cache", "conv": "cache", "gather": "cache_read",
                "h": "local", "scatter": "cache_publish", "call": "call"}
_SLOT_PUBLISH = {"token": "token_commit", "conv": "sequence_tail",
                 "gather": "before_h", "h": "scatter_complete",
                 "scatter": "scatter_complete", "call": "call_return"}


def _state_target(prefix, kind, request):
    return f"{prefix}.{_TARGET_FIELD[kind]}[{request}]"


def tensor_port(value, *, ready="", role="", owner="", storage="",
                generation=None):
    """Complete typed value port, including the physical layout view.

    A port is the serializable form of a :class:`TensorValue` plus the actual
    completion edge.  It keeps producer/output, storage/alias, the strided
    offset and the state generation, so a stage cannot fall back to a bare
    producer string and silently lose a narrowed subview.
    """
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        data = dict(value.to_dict())
    elif isinstance(value, Mapping):
        data = dict(value)
    else:
        raise ModelingError("gdn_state_port_requires_tensor_value")
    layout = dict(data.get("layout") or {})
    data.setdefault("dtype", "")
    data.setdefault("output", 0)
    data.setdefault("alias_of", "")
    data.setdefault("state_version", None)
    data.setdefault("binding", "static")
    data.setdefault("binding_name", "")
    data["offset"] = int(layout.get("offset", data.get("offset", 0)) or 0)
    data["shape"] = tuple(layout.get("shape") or data.get("shape") or ())
    data["strides"] = tuple(layout.get("strides") or data.get("strides") or ())
    data["storage_shape"] = tuple(layout.get("storage_shape")
                                  or data.get("storage_shape") or ())
    data["ready"] = str(ready or data.get("ready") or "")
    data["role"] = str(role or data.get("role") or "")
    data["owner"] = str(owner or data.get("owner") or "")
    data["storage"] = str(storage or data.get("storage") or "")
    if generation is not None:
        data["generation"] = int(generation)
    elif data.get("state_version") is not None:
        data["generation"] = int(data["state_version"])
    else:
        data["generation"] = None
    return data


def _slot_ports(values, slots):
    if values is None:
        return (None,) * slots
    if hasattr(values, "to_dict") or isinstance(values, Mapping):
        return (values,) + (None,) * max(0, slots - 1)
    values = tuple(values)
    if len(values) < slots:
        values = values + (None,) * (slots - len(values))
    return values[:slots]


def _resolve_token_decision(view, request, q, decision, pending):
    slot_pending = False
    if decision:
        if bool(decision.get("pending")):
            accepted, advance, slot_pending = 0, 0, True
        else:
            advance = int(decision.get("advanced", 0) or 0)
            accepted = int(decision.get("accepted", 0) or 0)
            if advance <= 0:
                accepted, advance, slot_pending = 0, 0, True
            elif not 1 <= advance <= q:
                raise ModelingError(f"gdn_state_advance_outside_query:{request}")
            elif q == 1:
                if advance != 1 or accepted != 0:
                    raise ModelingError(
                        f"gdn_state_single_row_acceptance_invalid:{request}")
            elif accepted not in (0, advance - 1):
                raise ModelingError(
                    f"gdn_state_accepted_advance_mismatch:{request}")
    elif q == 1:
        accepted, advance = 0, 1
    else:
        accepted_raw = int(getattr(view, "draft_accepted_tokens", 0) or 0)
        advance_raw = int(getattr(view, "draft_advanced_tokens", 0) or 0)
        if advance_raw <= 0:
            # Verification candidates exist but the acceptance event has
            # not been declared.  Do not infer that every row commits.
            accepted, advance, slot_pending = 0, 0, True
            pending = True
        else:
            if not 1 <= advance_raw <= q:
                raise ModelingError(f"gdn_state_advance_outside_query:{request}")
            accepted = advance_raw - 1
            if accepted_raw not in (0, accepted):
                raise ModelingError(f"gdn_state_accepted_advance_mismatch:{request}")
            advance = advance_raw
    return accepted, advance, slot_pending, pending


def _append_token_state_effects(effects, *, target, context, request, q, has_initial,
                                advance, slot_pending, decision_input, decision_ready,
                                heads, head_shards):
    if has_initial:
        effects.append(_state_effect(target, "read", context, ""))
    # Every query row owns a concrete candidate version; the accepted
    # commitment is one of these live versions, not an unbound future.
    for offset in range(q):
        effects.append(_state_effect(target, "write", context + offset + 1, ""))
    if slot_pending:
        commit = None
    else:
        commit = context + advance
        effects.append(_state_effect(
            target, "commit", commit, "", "acceptance_trace",
            f"acceptance[{request}]",
            decision_input=decision_input,
            decision_ready=decision_ready))
        for offset in range(advance, q):
            effects.append(_state_effect(
                target, "rollback", context + offset + 1, "",
                "acceptance_trace", f"acceptance[{request}]",
                decision_input=decision_input,
                decision_ready=decision_ready))
    # Candidate storage remains addressable per query row until the
    # request decision and the last asynchronous reader finish.
    slot_candidates = tuple({
        "version": context + offset + 1,
        "target": target,
        "request": request,
        "heads": int(heads or 0),
        "head_shards": int(head_shards or 1),
        "ready": "",
        "storage": f"{target}@candidate",
        "decision": decision_input,
    } for offset in range(q))
    return commit, slot_candidates


def _append_sequence_state_effects(effects, *, slot_direction, q, context, global_q,
                                   read_context, range_end, chunk, has_initial, target,
                                   remote_requested):
    final = context + global_q
    if slot_direction == "h":
        local_final = q
        local_chunks = tuple(min(chunk * step, q)
                             for step in range(1, (q + chunk - 1) // chunk + 1))
    else:
        local_final = None
        local_chunks = ()
    local_checkpoints = ()
    if slot_direction in {"h", "conv", "scatter"}:
        local_base = (read_context if slot_direction in {"conv", "scatter"}
                      else context)
        local_checkpoints = tuple(local_base + offset + 1
                                  for offset in range(q))
    slot_publish = _SLOT_PUBLISH[slot_direction]
    slot_scope = _SLOT_SCOPES[slot_direction]
    remote = bool(remote_requested and slot_direction in {"conv", "scatter"})
    local_commit = (context + range_end
                    if slot_direction in {"conv", "scatter"}
                    else (q if slot_direction == "h" else None))
    commit = final if (slot_direction in {"conv", "scatter"} and not remote) else None
    if remote:
        slot_publish = "remote_complete"
    if slot_direction == "gather":
        if has_initial:
            effects.append(_state_effect(
                target, "read", read_context, ""))
    elif slot_direction == "h":
        if has_initial:
            effects.append(_state_effect(
                target, "read", context, ""))
        effects.append(_state_effect(
            target, "write", q, ""))
    elif slot_direction == "scatter":
        if has_initial:
            effects.append(_state_effect(
                target, "read", read_context, ""))
        effects.append(_state_effect(
            target, "write", local_commit if remote else final, ""))
        if not remote:
            effects.append(_state_effect(
                target, "commit", final, ""))
    elif slot_direction == "call":
        if has_initial:
            effects.append(_state_effect(
                target, "read", context, ""))
        effects.append(_state_effect(
            target, "write", final, ""))
    else:  # conv
        if has_initial:
            effects.append(_state_effect(
                target, "read", read_context, ""))
        effects.append(_state_effect(
            target, "write", local_commit if remote else final, ""))
        if not remote:
            effects.append(_state_effect(
                target, "commit", final, ""))
    return local_final, local_chunks, local_checkpoints, slot_publish, slot_scope, local_commit, commit


def _append_active_state_slot(columns, effects, *, slot, view, request, slot_direction,
                              q, context, global_q, initial_state, remote_flags, uniform,
                              chunk, decision, decision_input, heads, head_shards,
                              remote_input, value_outputs, pending):
    columns["active_slots"].append(slot)
    has_initial = (bool(initial_state[slot]) if initial_state is not None
                   else context > 0)
    view_ranges = tuple(getattr(view, "query_ranges", ()) or ())
    range_start = int(view_ranges[0][0]) if view_ranges else 0
    range_end = int(view_ranges[-1][1]) if view_ranges else q
    read_context = (context + range_start
                    if slot_direction in {"scatter", "conv"} and range_start > 0
                    else context)
    if not has_initial:
        columns["fresh_slots"].append(slot)
    target = columns["targets"][-1]
    columns["read_versions"].append(read_context if has_initial else None)
    slot_candidates = ()
    local_commit = None
    local_final = None
    local_chunks = ()
    local_checkpoints = ()
    if slot_direction == "token":
        checkpoint_count = q
        accepted, advance, slot_pending, pending = _resolve_token_decision(
            view, request, q, decision, pending)
        columns["accepted_offsets"][-1] = accepted
        columns["advances"][-1] = advance
        commit, slot_candidates = _append_token_state_effects(
            effects, target=target, context=context, request=request, q=q,
            has_initial=has_initial, advance=advance, slot_pending=slot_pending,
            decision_input=decision_input, decision_ready=columns["decision_ready"][-1],
            heads=heads, head_shards=head_shards)
        slot_publish = "per_slot" if not uniform else "token_commit"
        slot_scope = "per_slot" if not uniform else "cache"
    else:
        checkpoint_count = 1
        (local_final, local_chunks, local_checkpoints, slot_publish, slot_scope,
         local_commit, commit) = _append_sequence_state_effects(
            effects, slot_direction=slot_direction, q=q, context=context, global_q=global_q,
            read_context=read_context, range_end=range_end, chunk=chunk, has_initial=has_initial,
            target=target, remote_requested=remote_flags[slot])
    columns["slot_scopes"].append(slot_scope)
    columns["slot_publish_points"].append(slot_publish)
    columns["local_commit_versions"].append(local_commit)
    columns["request_ids"].append(request)
    if slot_direction == "token":
        slot_policy = ("pending_acceptance_event" if slot_pending
                       else "token_commit")
    else:
        slot_policy = ({
            "conv": "remote_pending", "scatter": "remote_pending"}[slot_direction]
            if remote_flags[slot] and slot_direction in {"conv", "scatter"} else
            {"conv": "sequence_tail", "scatter": "scatter_complete",
             "h": "h_return_no_persistent_commit", "gather": "read_only",
             "call": "call_return_no_cache_commit"}[slot_direction])
    columns["slot_commit_policy"].append(slot_policy)
    if slot_policy == "pending_acceptance_event":
        columns["pending_slots"].append(slot)
    columns["checkpoints"].append(checkpoint_count)
    # The per-slot normalized commit is the only authority.  A pending
    # request never rewrites a different request's commit version.
    columns["commit_versions"].append(commit)
    columns["publish_versions"].append(
        (None if slot_direction in {"conv", "scatter"} and remote_flags[slot]
         else (context + global_q) if slot_direction in {"conv", "scatter"} else
         (commit if slot_direction == "token" else None)))
    columns["local_bank_versions"].append(local_final)
    columns["local_chunk_versions"].append(local_chunks)
    columns["local_checkpoint_versions"].append(local_checkpoints)
    columns["candidate_stores"].append(slot_candidates)
    columns["remote_inputs"].append(tensor_port(remote_input[slot], role="remote_input"))
    output_version = (columns["publish_versions"][-1] if columns["publish_versions"][-1] is not None
                      else (local_final if local_final is not None else commit))
    columns["value_outputs"].append(tensor_port(value_outputs[slot], role="state_output",
                                    generation=output_version))
    return pending


def _state_slot_geometry(view, slot, phase, slot_direction, global_lengths, seen):
    view_phase = (str(getattr(view, "phase", phase))
                  if phase == "mixed" else phase)
    if view_phase not in {"decode", "prefill"}:
        raise ModelingError(f"gdn_state_slot_phase_unknown:{view_phase}")
    slot_phase = view_phase
    if slot_direction == "token" and slot_phase != "decode":
        raise ModelingError(f"gdn_state_token_direction_requires_decode:{view_phase}")
    if slot_direction in {"gather", "h", "scatter"} and slot_phase != "prefill":
        raise ModelingError(f"gdn_state_prefill_direction_requires_prefill:{slot_direction}")
    request = str(getattr(view, "request_id", slot))
    if not request or request in seen:
        raise ModelingError(f"gdn_state_request_id_invalid:{request}")
    seen.add(request)
    q = int(getattr(view, "q_len", 0))
    context = int(getattr(view, "context", 0))
    if q < 0 or context < 0:
        raise ModelingError(f"gdn_state_geometry_invalid:{request}")
    if global_lengths is not None:
        global_q = int(global_lengths[slot])
    else:
        declared = int(getattr(view, "global_q_len", 0) or 0)
        global_q = declared if declared else q
    if global_q < q:
        raise ModelingError(f"gdn_state_global_query_below_local:{request}")
    ranges = tuple(tuple(int(value) for value in item)
                   for item in (getattr(view, "query_ranges", ()) or ()))
    if any(len(item) != 2 or item[0] < 0 or item[1] <= item[0]
           or item[1] > global_q for item in ranges):
        raise ModelingError(f"gdn_state_query_ranges_invalid:{request}")
    padding = bool(getattr(view, "padding", False))
    return slot_phase, request, q, context, global_q, ranges, padding


def _append_inactive_state_slot(columns, request):
    columns["checkpoints"].append(0)
    columns["read_versions"].append(None)
    columns["commit_versions"].append(None)
    columns["publish_versions"].append(None)
    columns["local_bank_versions"].append(None)
    columns["local_chunk_versions"].append(())
    columns["local_checkpoint_versions"].append(())
    columns["local_commit_versions"].append(None)
    columns["slot_commit_policy"].append("none")
    columns["request_ids"].append(request)
    columns["candidate_stores"].append(())
    columns["value_outputs"].append(None)
    columns["remote_inputs"].append(None)


def _collect_state_slots(*, views, slots, phase, slot_directions, global_lengths, target_prefix,
                         target_kind, decision_map, value_inputs, value_outputs, remote_input,
                         initial_state, remote_flags, uniform, chunk, heads, head_shards):
    seen: set[str] = set()
    columns = {name: [] for name in (
        "padding_slots", "active_slots", "skipped", "fresh_slots", "queries", "global_queries",
        "contexts", "query_ranges", "accepted_offsets", "advances", "checkpoints",
        "read_versions", "commit_versions", "publish_versions", "local_bank_versions",
        "local_chunk_versions", "local_checkpoint_versions", "targets", "request_ids",
        "local_commit_versions", "slot_commit_policy", "pending_slots", "slot_phases",
        "slot_scopes", "slot_publish_points", "candidate_stores", "decision_inputs",
        "decision_ready", "value_inputs", "value_outputs", "remote_inputs",
    )}
    pending = False
    effects: list[dict] = []

    for slot, view in enumerate(views):
        slot_direction = slot_directions[slot]
        slot_phase, request, q, context, global_q, ranges, padding = _state_slot_geometry(
            view, slot, phase, slot_direction, global_lengths, seen)
        columns["slot_phases"].append(slot_phase)
        columns["queries"].append(q)
        columns["global_queries"].append(global_q)
        columns["contexts"].append(context)
        columns["query_ranges"].append(ranges)
        columns["accepted_offsets"].append(None)
        columns["advances"].append(0)
        columns["targets"].append(_state_target(target_prefix, target_kind, request))
        decision = dict(decision_map.get(request) or {})
        decision_input = (f"acceptance[{request}]" if slot_direction == "token"
                          and not padding and q > 0 else None)
        columns["decision_inputs"].append(decision_input)
        columns["decision_ready"].append(str(decision.get("ready")
                                  or (decision_input or "")))
        columns["value_inputs"].append(tensor_port(value_inputs[slot], role="state_input"))

        if padding:
            columns["padding_slots"].append(slot)
        elif q == 0:
            columns["skipped"].append(slot)
        if padding or q == 0:
            _append_inactive_state_slot(columns, request)
            continue
        pending = _append_active_state_slot(
            columns, effects, slot=slot, view=view, request=request, slot_direction=slot_direction,
            q=q, context=context, global_q=global_q, initial_state=initial_state,
            remote_flags=remote_flags, uniform=uniform, chunk=chunk, decision=decision,
            decision_input=decision_input, heads=heads, head_shards=head_shards,
            remote_input=remote_input, value_outputs=value_outputs, pending=pending)
    for slot in range(len(views), slots):
        columns["slot_phases"].append("")
        columns["skipped"].append(slot)
        columns["queries"].append(0)
        columns["global_queries"].append(0)
        columns["contexts"].append(0)
        columns["query_ranges"].append(())
        columns["accepted_offsets"].append(None)
        columns["advances"].append(0)
        _append_inactive_state_slot(columns, "")
        columns["decision_inputs"].append(None)
        columns["decision_ready"].append("")
        columns["value_inputs"].append(None)
        columns["slot_scopes"].append("")
        columns["slot_publish_points"].append("")
        columns["targets"].append("")
    return columns, effects, pending


def _assemble_state_contract(columns, *, phase, contract_direction, target_kind, scope, publish_point,
                             slot_directions, state_dtype, conv_state_dtype, conv_kernel, state_layout,
                             index_row_stride, index_slots, slots, slot_indices, state_capacity,
                             capacity_lower_bound, slot_source, remote_flags, commit_policy, uniform,
                             head_shards, heads):
    copy_required = bool(index_row_stride > 1 and index_slots > 1)
    boundaries = ("cache_index_single_column_view",)
    if copy_required:
        boundaries += ("cache_index_normalized_copy",)
    if state_dtype is not None:
        boundaries += (f"recurrent_state_{state_dtype}_no_cast",)
    if conv_state_dtype is not None:
        boundaries += (f"conv_history_{conv_state_dtype}",)
    contract = {
        "phase": phase,
        "direction": contract_direction,
        "target_kind": target_kind,
        "scope": scope,
        "publish_point": publish_point,
        "slot_phases": tuple(columns["slot_phases"]),
        "slot_directions": tuple(slot_directions),
        "slot_scopes": tuple(columns["slot_scopes"]),
        "slot_publish_points": tuple(columns["slot_publish_points"]),
        "state_dtype": state_dtype or "",
        "conv_state_dtype": conv_state_dtype or "",
        "conv_state_layout": "slots_history_channels",
        "conv_kernel": conv_kernel,
        "state_layout": state_layout,
        "index_row_stride": index_row_stride,
        "index_slots": index_slots,
        "index_copy_required": copy_required,
        "slots": slots,
        "slot_indices": slot_indices,
        "state_capacity": state_capacity,
        "state_capacity_lower_bound": capacity_lower_bound,
        "slot_source": slot_source,
        "padding_slots": tuple(columns["padding_slots"]),
        "active_slots": tuple(columns["active_slots"]),
        "fresh_slots": tuple(columns["fresh_slots"]),
        "no_state_io_slots": tuple(sorted(columns["padding_slots"] + columns["skipped"])),
        "request_ids": tuple(columns["request_ids"]),
        "queries": tuple(columns["queries"]),
        "global_queries": tuple(columns["global_queries"]),
        "query_ranges": tuple(columns["query_ranges"]),
        "contexts": tuple(columns["contexts"]),
        "accepted_offsets": tuple(columns["accepted_offsets"]),
        "advances": tuple(columns["advances"]),
        "checkpoints": tuple(columns["checkpoints"]),
        "read_versions": tuple(columns["read_versions"]),
        "commit_versions": tuple(columns["commit_versions"]),
        "publish_versions": tuple(columns["publish_versions"]),
        "local_commit_versions": tuple(columns["local_commit_versions"]),
        "global_versions": tuple(
            ((columns["contexts"][slot] + columns["global_queries"][slot])
             if slot_directions[slot] in {"conv", "scatter"} and remote_flags[slot] and
             slot in columns["active_slots"] else None)
            for slot in range(slots)),
        "publish_pending": ("remote_producer"
                            if any(remote_flags[slot] for slot in columns["active_slots"]) and any(
                                slot_directions[slot] in {"conv", "scatter"}
                                for slot in columns["active_slots"])
                            else ""),
        "local_bank_versions": tuple(columns["local_bank_versions"]),
        "local_chunk_versions": tuple(columns["local_chunk_versions"]),
        "local_checkpoint_versions": tuple(columns["local_checkpoint_versions"]),
        "internal_commit_versions": (),
        "targets": tuple(columns["targets"]),
        "commit_policy": commit_policy,
        "slot_commit_policy": tuple(columns["slot_commit_policy"]),
        "pending_slots": tuple(columns["pending_slots"]),
        "decision_inputs": tuple(columns["decision_inputs"]),
        "decision_ready": tuple(columns["decision_ready"]),
        "candidate_stores": tuple(columns["candidate_stores"]),
        "candidate_write_point": "device_complete_before_token_commit",
        "accepted_checkpoint": ("per_slot" if not uniform else
                                "accepted_offset" if slot_directions[0] == "token"
                                else "final"),
        "rejected_checkpoints": "not_published",
        "value_inputs": tuple(columns["value_inputs"]),
        "value_outputs": tuple(columns["value_outputs"]),
        "remote_inputs": tuple(columns["remote_inputs"]),
        "head_shards": int(head_shards or 1),
        "heads": int(heads or 0),
        "copy_boundaries": boundaries,
    }
    return contract


def state_contract(*, views, phase, state_dtype, conv_state_dtype, conv_kernel,
                   target_prefix="gdn", zero_slots=0, chunk=GDN_CHUNK64_TOKENS,
                   index_row_stride=1, index_slots=None, state_layout="V,K",
                   initial_state=None, direction="token",
                   target_kind="recurrent", global_lengths=None,
                   slot_indices=None, state_capacity=None, slot_source="",
                   remote_publish=False, directions=None, decisions=None,
                   value_inputs=None, value_outputs=None, remote_input=None,
                   heads=0, head_shards=None):
    """Declare one state boundary at its real scope and occurrence.

    ``directions`` selects the actual event per slot.  The selected native
    mixed caller uses ``token`` for its speculative decode rows and ``conv``
    for its prefill rows in one physical convolution launch; the top-level
    direction becomes ``mixed`` but every slot keeps its own event, version
    and decision.  ``decisions`` supplies the actual request acceptance
    (accepted/advanced/pending/ready) instead of inferring it from a batch
    summary.  ``value_inputs``/``value_outputs`` must carry complete
    ``TensorValue`` descriptors (layout offsets included), never a producer
    label alone.
    """
    if phase not in {"decode", "prefill", "mixed"}:
        raise ModelingError(f"gdn_state_phase_unknown:{phase}")
    views = tuple(views)
    slots = len(views) + zero_slots
    if directions is None:
        slot_directions = (direction,) * slots
    else:
        slot_directions = tuple(directions)
        if len(slot_directions) != len(views):
            raise ModelingError("gdn_state_directions_must_match_slots")
        if any(value not in STATE_DIRECTIONS for value in slot_directions):
            raise ModelingError("gdn_state_direction_unknown")
        slot_directions = slot_directions + (slot_directions[0] if slot_directions
                                             else direction,) * zero_slots
    if any(value not in STATE_DIRECTIONS for value in slot_directions):
        raise ModelingError(f"gdn_state_direction_unknown:{direction}")
    uniform = len(set(slot_directions)) <= 1
    contract_direction = slot_directions[0] if uniform else "mixed"
    if target_kind not in STATE_TARGET_KINDS:
        raise ModelingError(f"gdn_state_target_kind_unknown:{target_kind}")
    if state_dtype is not None:
        dtype_bytes(state_dtype)
    if conv_state_dtype is not None:
        dtype_bytes(conv_state_dtype)
    if not isinstance(conv_kernel, int) or isinstance(conv_kernel, bool) or conv_kernel < 0:
        raise ModelingError(f"gdn_state_kernel_width_invalid:{conv_kernel}")
    if not isinstance(index_row_stride, int) or isinstance(index_row_stride, bool) \
            or index_row_stride < 1:
        raise ModelingError("gdn_state_index_row_stride_invalid")
    if not isinstance(zero_slots, int) or isinstance(zero_slots, bool) or zero_slots < 0:
        raise ModelingError("gdn_state_zero_slots_invalid")
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
        raise ModelingError("gdn_state_chunk_invalid")
    if index_slots is None:
        index_slots = slots
    if not isinstance(index_slots, int) or isinstance(index_slots, bool) or index_slots < slots:
        raise ModelingError(f"gdn_state_index_slots_invalid:{index_slots}:{slots}")
    if initial_state is not None:
        initial_state = tuple(bool(value) for value in initial_state)
        if len(initial_state) != len(views):
            raise ModelingError("gdn_state_initial_flags_must_match_slots")
    if global_lengths is not None:
        global_lengths = tuple(int(value) for value in global_lengths)
        if len(global_lengths) != len(views):
            raise ModelingError("gdn_state_global_lengths_must_match_slots")
    if slot_indices is not None:
        slot_indices = tuple(None if value is None else int(value)
                             for value in slot_indices)
        if len(slot_indices) != slots:
            raise ModelingError("gdn_state_slot_indices_must_match_slots")
        if any(value is not None and value < 0 for value in slot_indices):
            raise ModelingError("gdn_state_slot_indices_must_be_nonnegative")
    known_slots = tuple(value for value in (slot_indices or ())
                        if value is not None and value != 0)
    capacity_lower_bound = max(known_slots, default=0) + 1 if known_slots else None
    if state_capacity is not None:
        if isinstance(state_capacity, bool) or not isinstance(state_capacity, int) \
                or state_capacity < 1:
            raise ModelingError("gdn_state_capacity_invalid")
        if capacity_lower_bound is not None and capacity_lower_bound > state_capacity:
            raise ModelingError("gdn_state_slot_outside_capacity")
    if isinstance(remote_publish, (list, tuple)):
        remote_flags = tuple(bool(value) for value in remote_publish)
        if len(remote_flags) != len(views):
            raise ModelingError("gdn_state_remote_publish_must_match_slots")
    else:
        remote_flags = (bool(remote_publish),) * len(views)
    if not remote_flags:
        remote_flags = (bool(remote_publish),)
    value_inputs = _slot_ports(value_inputs, slots)
    value_outputs = _slot_ports(value_outputs, slots)
    remote_input = _slot_ports(remote_input, slots)
    decision_map = dict(decisions or {})
    head_shards = int(head_shards) if isinstance(head_shards, int) else None

    publish_point = "per_slot" if not uniform else _SLOT_PUBLISH[slot_directions[0]]
    scope = "per_slot" if not uniform else _SLOT_SCOPES[slot_directions[0]]
    columns, effects, pending = _collect_state_slots(
        views=views, slots=slots, phase=phase, slot_directions=slot_directions,
        global_lengths=global_lengths, target_prefix=target_prefix, target_kind=target_kind,
        decision_map=decision_map, value_inputs=value_inputs, value_outputs=value_outputs,
        remote_input=remote_input, initial_state=initial_state, remote_flags=remote_flags,
        uniform=uniform, chunk=chunk, heads=heads, head_shards=head_shards)
    if pending:
        commit_policy = "pending_acceptance_event"
    elif not uniform:
        commit_policy = "per_slot"
    elif slot_directions and slot_directions[0] == "token":
        commit_policy = "token_commit"
    elif slot_directions and slot_directions[0] == "conv":
        commit_policy = ("remote_pending"
                         if remote_flags and remote_flags[0] else "sequence_tail")
    elif slot_directions and slot_directions[0] == "scatter":
        commit_policy = ("remote_pending"
                         if remote_flags and remote_flags[0] else "scatter_complete")
    elif slot_directions and slot_directions[0] == "h":
        commit_policy = "h_return_no_persistent_commit"
    elif slot_directions and slot_directions[0] == "gather":
        commit_policy = "read_only"
    else:
        commit_policy = "call_return_no_cache_commit"

    contract = _assemble_state_contract(
        columns, phase=phase, contract_direction=contract_direction, target_kind=target_kind,
        scope=scope, publish_point=publish_point, slot_directions=slot_directions,
        state_dtype=state_dtype, conv_state_dtype=conv_state_dtype, conv_kernel=conv_kernel,
        state_layout=state_layout, index_row_stride=index_row_stride, index_slots=index_slots,
        slots=slots, slot_indices=slot_indices, state_capacity=state_capacity,
        capacity_lower_bound=capacity_lower_bound, slot_source=slot_source,
        remote_flags=remote_flags, commit_policy=commit_policy, uniform=uniform,
        head_shards=head_shards, heads=heads)
    return contract, tuple(effects)


def bind_state_ports(contract, op_id, *, heads=0, head_shards=None,
                     value_outputs=None, remote_input=None, remote_publish=None,
                     decision_ready=None):
    """Attach an actual stage completion and its complete value ports.

    Called after the physical op exists.  Candidate readiness is the whole
    launched head/shard store set, not an early per-head completion.  A
    missing explicit output port is derived from the same contract version
    that the effects publish.
    """
    if contract is None:
        return None, ()
    data = dict(contract)
    data["op_id"] = str(op_id)
    data["ready"] = str(op_id)
    if heads:
        data["heads"] = int(heads)
    if head_shards is not None:
        data["head_shards"] = int(head_shards)
    stores = []
    for slot, slot_stores in enumerate(contract.get("candidate_stores") or ()):
        row = []
        for store in slot_stores or ():
            item = dict(store)
            item.setdefault("heads", int(heads or 0))
            item["head_shards"] = int(item.get("head_shards")
                                      or data.get("head_shards") or 1)
            item["ready"] = str(op_id)
            item["completion"] = "all_head_shard_stores"
            row.append(item)
        stores.append(tuple(row))
    data["candidate_stores"] = tuple(stores)
    if decision_ready is not None:
        data["decision_ready"] = tuple(decision_ready)
    outputs = list(contract.get("value_outputs") or ())
    while len(outputs) < len(data.get("targets") or ()):
        outputs.append(None)
    versions = tuple(contract.get("publish_versions") or ())
    locals_ = tuple(contract.get("local_bank_versions") or ())
    commits = tuple(contract.get("commit_versions") or ())
    read_versions = tuple(contract.get("read_versions") or ())
    if value_outputs is not None:
        explicit = _slot_ports(value_outputs, len(outputs))
    else:
        explicit = (None,) * len(outputs)
    for slot in range(len(outputs)):
        if explicit[slot] is not None:
            outputs[slot] = tensor_port(explicit[slot], role="state_output",
                                        generation=(versions[slot]
                                                    if slot < len(versions) else None))
            continue
        if outputs[slot] is not None:
            item = dict(outputs[slot])
            item["ready"] = str(op_id)
            item["owner"] = str(op_id)
            outputs[slot] = item
            continue
        if slot >= len(data.get("targets") or ()) or not data["targets"][slot]:
            continue
        slot_dirs = tuple(contract.get("slot_directions") or ())
        slot_direction = (slot_dirs[slot] if slot < len(slot_dirs)
                          else contract.get("direction", ""))
        version = (versions[slot] if slot < len(versions) else None)
        local_version = (locals_[slot] if slot < len(locals_) else None)
        if slot_direction in {"h", "gather"}:
            # H returns a local chunk bank; the persistent cache generation is
            # still the version H read.  Gather materializes that same initial
            # generation for H.  Keep both identities on the port.
            version = (read_versions[slot]
                       if slot < len(read_versions)
                       and read_versions[slot] is not None else local_version)
        elif version is None:
            version = (local_version if local_version is not None else
                       (commits[slot] if slot < len(commits) else None))
        outputs[slot] = tensor_port({
            "producer": str(op_id), "dtype": contract.get("state_dtype") or "fp32",
            "output": data["targets"][slot], "alias_of": "",
            "state_version": version, "binding": "static", "binding_name": "",
            "local_version": local_version,
            "layout": {"shape": (), "strides": (), "offset": 0,
                       "storage_shape": ()},
        }, ready=str(op_id), role="state_output", owner=str(op_id),
            storage=data["targets"][slot], generation=version)
    data["value_outputs"] = tuple(outputs)
    if remote_input is not None:
        data["remote_inputs"] = _slot_ports(remote_input, len(data["targets"]))
    if remote_publish is not None:
        data["remote_publish"] = remote_publish
    return data, tuple(item for item in outputs if item is not None)
