# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve source KDA bindings for the recurrent graph."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Final, Literal

from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.prediction.operators.kda.leaf import beta_contract
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import JsonTree, project_json
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import (
    KERNEL_READINESS_VALUES,
    KernelBinding,
    KernelReadiness,
    OwnerMemoryResidency,
    OwnerScheduleSpec,
    SerialPhaseSpec,
)
from mindie_agent.sim.schema.workload import RequestView

FP32_RECORD_BYTES: Final = 4
KDA_RECORD_KEY_GATE_FIELDS: Final = 2
KDA_MAX_QUERY_ROWS = 8
KDA_SAFE_GATE_LOWER_BOUND_MIN = -5.0
KDA_SAFE_GATE_LOWER_BOUND_MAX = 0.0
NATIVE_KDA_MECHANISM = "recurrent_decode_native_kernels"
NATIVE_KDA_SELECTOR = "kda"


GENERIC_NAMES = frozenset({"recurrent_scan", "recurrent_vector", "short_convolution",
                           "delta_gates", "qk_l2norm"})


def record_head_bytes(dk: int, dv: int, kg_dtype: str = "bf16") -> int:
    """Per-token per-head compact trajectory record (FP32 correction + k/g)."""
    return int(dv) * FP32_RECORD_BYTES + KDA_RECORD_KEY_GATE_FIELDS * int(dk) * int(dtype_bytes(kg_dtype))

def gdn_record_head_bytes(dk: int, dv: int) -> int:
    """Qwen GDN compact record: ``(Dk + Dv + 1)`` FP32 elements per token/head."""
    return (int(dk) + int(dv) + 1) * FP32_RECORD_BYTES


def explicit_generic(kernels: Mapping[str, Iterable[str]]) -> bool:
    recipes = set(kernels.get("recipes", ()))
    families = set(kernels.get("families", ()))
    programs = set(kernels.get("programs", ()))
    names = recipes | families | programs
    return any(name in GENERIC_NAMES
               or (name.startswith("recurrent_scan")
                   and name[len("recurrent_scan"):].isdigit())
               for name in names)


def parse_gate_lower_bound(value: JsonTree) -> tuple[float | None, bool]:
    """Validate optional KDA safe-gate lower bound against CANN ``[-5, 0)``."""
    if value is None:
        return None, True
    if (isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        return None, False
    bound = float(value)
    if not (KDA_SAFE_GATE_LOWER_BOUND_MIN <= bound < KDA_SAFE_GATE_LOWER_BOUND_MAX):
        return None, False
    return bound, True


def gate_bound(plan: LayerPlan) -> tuple[float | None, bool]:
    """Exact optional bound carried from the source linear_attn_config."""
    bound = plan.kda_gate_lower_bound
    return parse_gate_lower_bound(bound.value if bound.present else None)


def options(
    plan: LayerPlan, *, activation_dtype: str, views: Sequence[RequestView] | None = None,
    caller_variant: Literal["glm", "kimi", "generic"] = "generic",
) -> JsonObject | None:
    bound, valid = gate_bound(plan)
    if not valid:
        return None
    sigmoid, beta_dtype = beta_contract(
        caller_variant, activation_dtype, use_sigmoid=True, beta_dtype=activation_dtype,
    )
    return {
        "safe_gate": bound is not None,
        "use_beta_sigmoid": sigmoid,
        "allow_neg_eigval": False,
        "gate_dtype": activation_dtype,
        "beta_dtype": beta_dtype,
        "has_a_log": True,
        "has_dt_bias": True,
    }


def eligible(
    *, plan: LayerPlan, arch: str, phase: str, kernels: Mapping[str, Iterable[str]],
    views: Sequence[RequestView] | None = None,
) -> bool:
    if plan.attention != "kda" or phase != "decode":
        return False
    if arch != "A5":
        return False
    if "kda" in kernels.get("lowerings", {}):
        return False
    if explicit_generic(kernels):
        return False
    if views is not None:
        if any(view.phase != "decode" for view in views):
            return False
        # The native recurrent source is valid only for per-sequence q 1..8.
        lengths = tuple(view.q_len for view in views)
        if (not lengths or any(type(q) is not int or not 1 <= q <= KDA_MAX_QUERY_ROWS
                               for q in lengths)):
            return False
    return True


def resolve_kda_source(
    plan: LayerPlan, *, arch: str, phase: str, kernels: Mapping[str, Iterable[str]],
    activation_dtype: str, views: Sequence[RequestView] | None = None,
    caller_variant: Literal["glm", "kimi", "generic"] = "generic",
) -> JsonObject | None:
    """One source-default resolution used by body defaults and serving."""
    if not eligible(plan=plan, arch=arch, phase=phase, kernels=kernels, views=views):
        return None
    return options(plan, activation_dtype=activation_dtype, views=views, caller_variant=caller_variant)


def _config_record(raw: JsonTree, name: str) -> Mapping[str, JsonTree]:
    if raw is None or raw is JsonNull.NULL:
        return {}
    if isinstance(raw, Mapping):
        return raw
    if not isinstance(raw, (list, tuple)):
        raise ModelingError(f"operator_record_expected:{name}")
    result: dict[str, JsonTree] = {}
    for entry in raw:
        if not isinstance(entry, (list, tuple)):
            raise ModelingError(f"operator_array_expected:{name}")
        key, value = entry
        if not isinstance(key, str):
            raise ModelingError(f"operator_text_expected:{name}")
        result[key] = value
    return result


def _native_kda_excluded(report: JsonTree) -> bool:
    exclusions = _config_record(report, "feature_track_report").get("explicit_excluded")
    if exclusions is None or exclusions is JsonNull.NULL:
        return False
    if not isinstance(exclusions, (list, tuple)):
        raise ModelingError("operator_array_expected:explicit_excluded")
    return NATIVE_KDA_MECHANISM in exclusions


def _native_kda_config(
    runtime: Software, key: Literal["execution_policy", "feature_track_report"],
) -> JsonValue:
    return next((value for name, value in reversed(runtime.metadata) if name == key), JsonNull.NULL)


def native_kda_forbidden(runtime: Software) -> bool:
    """True when the runtime explicitly retains the analytical KDA source.

    ``va_recommended=False`` disables every optional fused lowering, and an
    explicit ``recurrent_decode_native_kernels`` exclusion owns the ``kda``
    selector its mechanism would install.  A bare declaration without either
    policy is still allowed to resolve the structural source default.
    """
    policy = _config_record(_native_kda_config(runtime, "execution_policy"), "execution_policy")
    if policy.get("automatic_optional_fusions") is False:
        return True
    return _native_kda_excluded(_native_kda_config(runtime, "feature_track_report"))


def strip_excluded_native_kda(runtime: Software | None) -> Software | None:
    """Remove an automatic ``kda`` lowering when its mechanism is excluded.

    ``compose`` already removes every declared selector owned by an explicit
    exclusion, so a binding that survives into the body was installed by the
    structural default.  Dropping it here keeps the graph analytical instead of
    re-acquiring the excluded kernel through ``body_defaults``.
    """
    if runtime is None:
        return runtime
    if not _native_kda_excluded(_native_kda_config(runtime, "feature_track_report")):
        return runtime
    kernels = dict(runtime.kernels)
    raw_lowerings = kernels.get("lowerings")
    lowerings = (
        dict(raw_lowerings) if isinstance(raw_lowerings, dict)
        else {key: project_json(value) for key, value in _config_record(raw_lowerings or JsonNull.NULL, "lowerings").items()}
    )
    if NATIVE_KDA_SELECTOR not in lowerings:
        return runtime
    lowerings.pop(NATIVE_KDA_SELECTOR)
    kernels["lowerings"] = lowerings
    return replace(runtime, kernels=kernels)


# Resident-state source kernel workspace requirement.
GDN_RESIDENT_UB_BYTES = 247_808


REVERSE_FMA_OPS_PER_STATE_ELEMENT = 2
GDN_RECORD_SCALAR_FIELDS = 1
KDA_KG_SCALAR_OPS_PER_KEY_ELEM = 9
GDN_KEY_DECAY_SCALAR_OPS_PER_KEY_ELEM = 2
GDN_COMMIT_HEAD_TILE = 2
GDN_COMMIT_UB_MATRICES = 2
GDN_BOUNDARY_COMMIT_UB_MATRICES = 6
GDN_COMMIT_UB_HEADROOM_ROWS = 2
GDN_DEFAULT_VALUE_TILE = 64
GDN_GROUPED_DIM = 128
A3_UB_BYTES = 196_608
A5_UB_BYTES = 262_144
DEFAULT_NULL_BLOCK_ID = -1
ALIGN_DEFAULT_NULL_BLOCK_ID = 0
COMMIT_KERNEL_BACKEND: Final = "Triton"
GDN_COMMIT_KERNEL_ID = "_commit_gdn_state_kernel"
GDN_GROUPED_COMMIT_KERNEL_ID = "_commit_gdn_state_grouped_kernel"
KDA_COMMIT_KERNEL_ID = "kda_recoverssm_commit"
ASYNC_COMMIT_STREAM = "recover_ssm_commit_aux"
ASYNC_COMMIT_AIV_NUMERATOR = 3
ASYNC_COMMIT_AIV_DENOMINATOR = 4


def _cap_async_commit_aivs(available_aivs: int | None, async_commit: bool) -> int | None:
    """Partition AIV ownership to 3/4 of physical AIVs when async commit overlaps draft."""
    if not async_commit or available_aivs is None or int(available_aivs) <= 0:
        return available_aivs
    return max(
        1,
        (int(available_aivs) * ASYNC_COMMIT_AIV_NUMERATOR) // ASYNC_COMMIT_AIV_DENOMINATOR,
    )


def _next_power_of_two(value: int) -> int:
    n = max(1, int(value))
    return 1 << (n - 1).bit_length()


def _is_a5_arch_family(arch_family: str) -> bool:
    low = str(arch_family or "").strip().lower()
    return any(tok in low for tok in ("3510", "35", "950", "a5"))


def _is_align_mode_active(align_mode: bool | None, runtime: Software | None) -> bool:
    if align_mode is not None:
        return align_mode
    entries = runtime.metadata if runtime is not None else ()
    align_flag = declared_field(entries, "align_mode")
    if align_flag.present:
        return bool(align_flag.value)
    cache_mode = str(declared_field(entries, "mamba_cache_mode").value_or("") or "").strip().lower()
    if cache_mode:
        return cache_mode == "align"
    return bool(declared_field(entries, "enable_prefix_caching").value_or(False))


KDA_GROUPED_HEAD_COUNTS = frozenset({32, 64})


def resolve_commit_tile_geometry(
    *,
    family_kind: str,
    dk: int,
    dv: int,
    heads: int,
    arch_family: str,
    state_dtype: str = "fp32",
    align_mode: bool = False,
    ub_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Exact upstream Triton ``(BV, v_tiles, head_groups)`` for GDN and KDA commit kernels.

    Both ``kda/recoverssm.py:1467`` and ``gdn_recoverssm_commit.py:412`` size UB
    from FP32 correction/replay data (4 B/elem). For KDA, pass ``align_mode=False``
    for the ordinary launch and ``align_mode=True`` exclusively for the separate
    boundary launch.
    """
    block_k = _next_power_of_two(dk)
    is_a5 = _is_a5_arch_family(arch_family)
    elem_bytes = FP32_RECORD_BYTES
    eff_ub = int(ub_bytes) if (ub_bytes is not None and int(ub_bytes) > 0) else (
        A5_UB_BYTES if is_a5 else A3_UB_BYTES
    )
    if family_kind == "kda":
        grouped = (
            is_a5
            and str(state_dtype).lower() == "fp32"
            and int(dk) == GDN_GROUPED_DIM
            and int(dv) == GDN_GROUPED_DIM
            and int(heads) in KDA_GROUPED_HEAD_COUNTS
        )
        value_tile = GDN_DEFAULT_VALUE_TILE
        if grouped:
            head_groups = max(1, int(heads) // GDN_COMMIT_HEAD_TILE)
        else:
            if is_a5:
                value_tile *= 2
            bytes_per_row = GDN_COMMIT_UB_MATRICES * block_k * elem_bytes
            max_rows = max(1, eff_ub // max(1, bytes_per_row) - GDN_COMMIT_UB_HEADROOM_ROWS)
            value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
            head_groups = max(1, int(heads))
        if align_mode:
            b_bytes = GDN_BOUNDARY_COMMIT_UB_MATRICES * block_k * elem_bytes
            if grouped:
                b_bytes *= GDN_COMMIT_HEAD_TILE
            b_max = max(1, eff_ub // max(1, b_bytes) - GDN_COMMIT_UB_HEADROOM_ROWS)
            value_tile = min(GDN_DEFAULT_VALUE_TILE, 1 << (b_max.bit_length() - 1))
        block_v = min(_next_power_of_two(dv), max(1, value_tile))
        v_tiles = max(1, math.ceil(max(1, int(dv)) / block_v))
        return block_v, v_tiles, head_groups
    grouped = (
        is_a5 and int(dk) == GDN_GROUPED_DIM and int(dv) == GDN_GROUPED_DIM
        and int(heads) >= GDN_COMMIT_HEAD_TILE
        and int(heads) % GDN_COMMIT_HEAD_TILE == 0
    )
    head_groups = max(1, int(heads) // GDN_COMMIT_HEAD_TILE) if grouped else max(1, int(heads))
    value_tile = GDN_DEFAULT_VALUE_TILE
    if not grouped and is_a5 and not align_mode:
        value_tile *= 2
    ub_matrices = GDN_BOUNDARY_COMMIT_UB_MATRICES if align_mode else GDN_COMMIT_UB_MATRICES
    bytes_per_row = ub_matrices * block_k * elem_bytes
    if grouped:
        bytes_per_row *= GDN_COMMIT_HEAD_TILE
    max_rows = max(1, eff_ub // max(1, bytes_per_row) - GDN_COMMIT_UB_HEADROOM_ROWS)
    value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
    block_v = min(_next_power_of_two(dv), max(1, value_tile))
    v_tiles = max(1, math.ceil(max(1, int(dv)) / block_v))
    return block_v, v_tiles, head_groups


def compute_recover_ssm_commit_work(
    *,
    family_kind: str,
    accepted_per_request: Sequence[int],
    heads: int,
    dk: int,
    dv: int,
    state_dtype: str = "fp32",
    kg_dtype: str = "bf16",
    v_tiles: int = 1,
    boundary_ops: int = 0,
    boundary_write_bytes: float = 0.0,
    record_bytes_override: float | None = None,
    state_bytes_override: float | None = None,
) -> dict[str, int | float]:
    """Single source of truth for G4 RecoverSSM commit work (shared with governed planner)."""
    active_counts = [int(a_i) for a_i in accepted_per_request if int(a_i) > 0]
    active_seqs = len(active_counts)
    total_tokens = sum(active_counts)
    state_elements = int(heads) * int(dk) * int(dv)
    if state_bytes_override is not None:
        per_seq_state = float(state_bytes_override)
    else:
        per_seq_state = float(state_elements) * float(dtype_bytes(state_dtype))
    if record_bytes_override is not None:
        unique_per_tok = float(record_bytes_override)
    elif family_kind == "gdn":
        unique_per_tok = float(int(heads) * gdn_record_head_bytes(dk, dv))
    else:
        unique_per_tok = float(int(heads) * record_head_bytes(dk, dv, kg_dtype))
    unique_rec_read = float(total_tokens) * unique_per_tok
    eff_v_tiles = max(1, int(v_tiles))
    if record_bytes_override is not None and eff_v_tiles <= 1:
        phys_rec_read = unique_rec_read
    elif family_kind == "gdn":
        phys_rec_read = float(total_tokens) * float(int(heads)) * float(
            FP32_RECORD_BYTES * int(dv)
            + eff_v_tiles * FP32_RECORD_BYTES * (int(dk) + GDN_RECORD_SCALAR_FIELDS)
        )
    elif family_kind == "kda":
        phys_rec_read = float(total_tokens) * float(int(heads)) * (
            float(int(dv)) * FP32_RECORD_BYTES
            + float(eff_v_tiles) * 2.0 * float(int(dk)) * float(dtype_bytes(kg_dtype))
        )
    else:
        phys_rec_read = unique_rec_read
    matrix_ops = (
        REVERSE_FMA_OPS_PER_STATE_ELEMENT * (total_tokens + active_seqs) * state_elements
        if active_seqs > 0 else 0
    )
    scalar_coeff = (
        GDN_KEY_DECAY_SCALAR_OPS_PER_KEY_ELEM
        if family_kind == "gdn"
        else KDA_KG_SCALAR_OPS_PER_KEY_ELEM
    )
    scalar_aux_ops = total_tokens * int(heads) * int(dk) * scalar_coeff
    return {
        "active_sequences": active_seqs,
        "total_tokens": total_tokens,
        "state_elements": state_elements,
        "state_bytes_per_seq": per_seq_state,
        "record_bytes_per_token": unique_per_tok,
        "unique_record_read_bytes": unique_rec_read,
        "physical_tiled_record_read_bytes": phys_rec_read,
        "state_read_bytes": float(active_seqs) * per_seq_state,
        "state_write_bytes": float(active_seqs) * per_seq_state + float(boundary_write_bytes),
        "matrix_ops": matrix_ops,
        "boundary_ops": int(boundary_ops),
        "vector_ops": int(matrix_ops + int(boundary_ops)),
        "scalar_aux_ops": scalar_aux_ops,
    }


def _resolve_arch_family(
    runtime: Software | None, *, machine: Hardware | None = None,
) -> str:
    entries = runtime.metadata if runtime is not None else ()
    for candidate in (
        declared_field(entries, "arch_family").value_or(""),
        machine.arch_family if machine is not None else "",
    ):
        text = str(candidate or "").strip()
        if text:
            return text
    raise ModelingError("recover_ssm_arch_family_required")


def _available_aivs(machine: Hardware | None) -> int | None:
    if machine is None:
        return None
    units = machine.dies[0].owner_count("vector") if machine.dies else 0
    return units if units > 0 else None


def _readiness_by_name(name: str) -> KernelReadiness | None:
    return next((value for value in KERNEL_READINESS_VALUES if value == name), None)


def _track_readiness(track: str) -> KernelReadiness | None:
    if track == "proposed":
        return "proposed_pr"
    if track == "target":
        return "synthesized_target"
    return _readiness_by_name(track)


def _resolve_readiness(runtime: Software | None, *, family_kind: str) -> KernelReadiness:
    """Resolve KernelBinding readiness strictly from the selected feature or stack track."""
    entries = runtime.metadata if runtime is not None else ()
    if bool(declared_field(entries, "raw_eager").value_or(False)):
        raise ModelingError("recover_ssm_incompatible_with_eager_track")
    spine = declared_field(entries, "single_spine").value_or({})
    if isinstance(spine, Mapping):
        track_spec = spine.get("track_spec")
        if isinstance(track_spec, Mapping) and str(track_spec.get("track", "")).strip().lower() == "eager":
            raise ModelingError("recover_ssm_incompatible_with_eager_track")
        if str(spine.get("stack_track") or "").strip().lower() == "eager":
            raise ModelingError("recover_ssm_incompatible_with_eager_track")
    explicit = str(declared_field(entries, "recover_ssm_readiness").value_or("") or "").strip()
    if explicit:
        readiness = _readiness_by_name(explicit)
        if readiness is None:
            raise ModelingError(f"recover_ssm_invalid_readiness:{explicit!r}")
        return readiness
    if isinstance(spine, Mapping):
        track_spec = spine.get("track_spec")
        if isinstance(track_spec, Mapping):
            target_mech = "fused_recover_ssm"
            active = track_spec.get("active_bindings")
            for binding in active if isinstance(active, (tuple, list)) else ():
                if isinstance(binding, Mapping) and binding.get("mechanism_id") == target_mech:
                    state = str(binding.get("readiness") or binding.get("state") or "").strip()
                    readiness = _readiness_by_name(state)
                    if readiness is not None:
                        return readiness
            track = str(track_spec.get("track", "")).strip().lower()
            readiness = _track_readiness(track)
            if readiness is not None:
                return readiness
        stack_track = str(spine.get("stack_track") or "").strip().lower()
        readiness = _track_readiness(stack_track)
        if readiness is not None:
            return readiness
    raise ModelingError(f"recover_ssm_readiness_unresolved:{family_kind}")


def _commit_kernel_binding(
    *, family_kind: str, runtime: Software | None, arch_family: str, grouped_heads: bool = False,
) -> KernelBinding:
    kernel_id = KDA_COMMIT_KERNEL_ID
    if family_kind == "gdn":
        kernel_id = GDN_GROUPED_COMMIT_KERNEL_ID if grouped_heads else GDN_COMMIT_KERNEL_ID
    return KernelBinding(
        kernel_id=kernel_id,
        backend=COMMIT_KERNEL_BACKEND,
        arch_family=arch_family,
        submodule="recurrent_state",
        macro_module="attention",
        readiness=_resolve_readiness(runtime, family_kind=family_kind),
        recipe_id="recover_ssm_commit",
    )


def _commit_owner_schedule(
    active_count: int,
    heads: int,
    dk: int,
    dv: int,
    total_tokens: int,
    read_bytes: float,
    write_bytes: float,
    vector_ops: float,
    state_dtype: str,
    *,
    num_layers: int = 1,
    v_tiles: int = 1,
    head_groups: int | None = None,
    available_aivs: int | None = None,
    total_aivs: int | None = None,
) -> OwnerScheduleSpec:
    """Physical Triton 1D flattened grid distributed across physical rank AIVs."""
    eff_head_groups = max(1, int(head_groups)) if head_groups is not None else max(1, int(heads))
    work_tiles = active_count * max(1, int(num_layers)) * eff_head_groups * max(1, int(v_tiles))
    has_cap = available_aivs is not None and int(available_aivs) > 0
    cap_aivs = max(0, available_aivs) if available_aivs is not None else 0
    owners = min(work_tiles, cap_aivs) if has_cap else work_tiles
    phys_total = int(total_aivs) if (total_aivs is not None and int(total_aivs) > 0) else cap_aivs
    total_owners = max(phys_total, owners) if phys_total > 0 else max(1, owners)
    max_tiles = math.ceil(work_tiles / owners) if owners > 0 else 0
    per_head_state = int(dk * dv * dtype_bytes(state_dtype))
    ub_live = max(FP32_RECORD_BYTES, per_head_state // max(1, int(v_tiles)))
    denom = float(max(1, owners))
    phases: tuple[SerialPhaseSpec, ...] = ()
    if owners > 0:
        phases = (
            SerialPhaseSpec("state_record_load", "mte2", read_bytes / denom, "bytes"),
            SerialPhaseSpec("ssm_replay_step", "vec_alu", vector_ops / denom, "op",
                            dependent_chain_steps=max(1, total_tokens)),
            SerialPhaseSpec("state_publish", "mte3", write_bytes / denom, "bytes"),
        )
    return OwnerScheduleSpec(
        owner_kind="aiv",
        tiling_strategy="triton_1d_flattened_seq_layer_head_vtile",
        parallel_axis="active_seq_x_layer_x_head_x_vtile",
        work_tiles=work_tiles,
        launched_owners=owners,
        active_owners=owners,
        total_owners=total_owners,
        max_tiles_per_owner=max_tiles,
        residency=OwnerMemoryResidency(
            ub_live_bytes=ub_live,
            ub_capacity_bytes=0,
            owner_mte2_bytes=(read_bytes / denom) if owners > 0 else 0.0,
            owner_mte3_bytes=(write_bytes / denom) if owners > 0 else 0.0,
            shared_hbm_read_bytes=read_bytes,
            shared_hbm_write_bytes=write_bytes,
            l2_admission_mode="reuse",
        ),
        serial_phases=phases,
        dispatch_envelope_source="triton_1d_grid",
    )


def commit_integer(value: JsonValue | None) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"recover_ssm_expected_integer:{value!r}")


def commit_number(value: JsonValue | None) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"recover_ssm_expected_number:{value!r}")


def _lookup_block_table_row(
    raw_tables: JsonValue | None, req_id: str, req_ordinal: int,
) -> Sequence[JsonValue] | None:
    if isinstance(raw_tables, Mapping):
        row = raw_tables.get(req_id)
        return row if isinstance(row, (list, tuple)) else None
    if isinstance(raw_tables, (list, tuple)) and 0 <= req_ordinal < len(raw_tables):
        row = raw_tables[req_ordinal]
        return row if isinstance(row, (list, tuple)) else None
    return None


def _has_align_boundary(
    family_kind: str, *, b_idx: int, f_idx: int, j_i: int, u_i: int, null_id: int,
) -> bool:
    """KDA (`kda/recoverssm.py:406`) vs GDN (`gdn_recoverssm_commit.py:145-146`) boundary predicate."""
    if b_idx <= null_id or j_i <= 0:
        return False
    if family_kind == "kda":
        return True
    return not ((b_idx == f_idx) and (j_i == u_i))


def _evaluate_align_boundaries(
    active_selected: Sequence[tuple[str, int]],
    *,
    active_views: Sequence[RequestView] = (),
    runtime: Software | None,
    mamba_block_size: int = 0,
    state_elements: int,
    state_bytes: float,
    align_mode: bool = False,
    family_kind: str = "gdn",
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], int, float, int]:
    """Evaluate exact upstream null-slot & align-boundary guards per family."""
    entries = runtime.metadata if runtime is not None else ()
    raw_bounds = next(iter(declared_field(entries, "recover_ssm_boundaries").entries), None)
    raw_tables = next(iter(declared_field(entries, "mamba_block_table").entries), None)
    view_by_id = {str(v.request_id): v for v in active_views}
    ordinal_by_id = {str(v.request_id): idx for idx, v in enumerate(active_views)}
    block_size = commit_integer(
        mamba_block_size
        or declared_field(entries, "mamba_block_size").value_or(0)
        or (runtime.kv_block_size if runtime is not None else 0)
        or 0
    )
    ordinary_selected: list[tuple[str, int]] = []
    boundary_selected: list[tuple[str, int]] = []
    boundary_ops = 0
    boundary_write = 0.0
    triggered_count = 0
    for idx, (req_id, u_i) in enumerate(active_selected):
        view = view_by_id.get(req_id)
        typed_bound = (view.recover_ssm_boundary.value
                       if view is not None and view.recover_ssm_boundary.present else None)
        src_slot = view.state_slot.value if view is not None and view.state_slot.present else None
        entry = raw_bounds.get(req_id) if isinstance(raw_bounds, Mapping) else None
        if typed_bound is not None or isinstance(entry, Mapping):
            src_raw: JsonValue | None
            if typed_bound is not None:
                null_id = typed_bound.null_block_id
                source = typed_bound.source_state_idx
                src_raw = (next(iter(source.value.entries), None) if source.specified else src_slot)
                final = typed_bound.final_state_idx
                f_idx = final.value_or(null_id + 1)
                has_final_key = final.present
                b_idx = typed_bound.boundary_state_idx.value_or(null_id)
                j_i = typed_bound.boundary_tokens
            else:
                assert isinstance(entry, Mapping)
                null_id = commit_integer(entry.get("null_block_id", DEFAULT_NULL_BLOCK_ID))
                src_raw = entry.get("source_state_idx", src_slot)
                has_final_key = "final_state_idx" in entry and entry["final_state_idx"] is not None
                f_idx = commit_integer(entry["final_state_idx"]) if has_final_key else null_id + 1
                b_idx = commit_integer(entry.get("boundary_state_idx", null_id))
                j_i = commit_integer(entry.get("boundary_tokens", 0) or 0)
            if src_raw is not None and src_raw is not JsonNull.NULL and commit_integer(src_raw) <= null_id:
                continue
            if has_final_key and f_idx <= null_id:
                continue
            has_boundary = _has_align_boundary(
                family_kind, b_idx=b_idx, f_idx=f_idx, j_i=j_i, u_i=u_i, null_id=null_id,
            )
            if has_boundary:
                boundary_selected.append((req_id, u_i))
                boundary_ops += REVERSE_FMA_OPS_PER_STATE_ELEMENT * (j_i + 1) * state_elements
                boundary_write += float(state_bytes)
                triggered_count += 1
            else:
                ordinary_selected.append((req_id, u_i))
            continue
        null_id = commit_integer(declared_field(entries, "null_block_id").value_or(ALIGN_DEFAULT_NULL_BLOCK_ID) or ALIGN_DEFAULT_NULL_BLOCK_ID)
        if src_slot is not None and int(src_slot) <= null_id:
            continue
        if align_mode and block_size > 0 and view is not None:
            num_computed = int(view.context or 0)
            final_num = num_computed + int(u_i)
            req_ord = ordinal_by_id.get(req_id, idx)
            typed_tbl = view.mamba_block_table
            req_table = typed_tbl if typed_tbl else _lookup_block_table_row(raw_tables, req_id, req_ord)
            if req_table is not None:
                if not req_table:
                    continue
                final_col = min(max(final_num - 1, 0) // block_size, len(req_table) - 1)
                f_raw = req_table[final_col]
                f_idx = null_id if f_raw is None else commit_integer(f_raw)
                if f_idx <= null_id:
                    continue
                next_boundary = (num_computed // block_size + 1) * block_size
                crosses = final_num >= next_boundary
                boundary_col = next_boundary // block_size - 1
                j_i = next_boundary - num_computed
                if crosses and 0 <= boundary_col < len(req_table):
                    b_raw = req_table[boundary_col]
                    b_idx = null_id if b_raw is None else commit_integer(b_raw)
                else:
                    b_idx = null_id
                has_boundary = crosses and _has_align_boundary(
                    family_kind, b_idx=b_idx, f_idx=f_idx, j_i=j_i, u_i=u_i, null_id=null_id,
                )
                if has_boundary:
                    boundary_selected.append((req_id, u_i))
                    boundary_ops += REVERSE_FMA_OPS_PER_STATE_ELEMENT * (j_i + 1) * state_elements
                    boundary_write += float(state_bytes)
                    triggered_count += 1
                else:
                    ordinary_selected.append((req_id, u_i))
                continue
            next_boundary = (num_computed // block_size + 1) * block_size
            if final_num >= next_boundary:
                final_col = max(final_num - 1, 0) // block_size
                boundary_col = next_boundary // block_size - 1
                j_i = next_boundary - num_computed
                if (family_kind == "kda" or not (final_col == boundary_col and j_i == u_i)) and j_i > 0:
                    boundary_selected.append((req_id, u_i))
                    boundary_ops += REVERSE_FMA_OPS_PER_STATE_ELEMENT * (j_i + 1) * state_elements
                    boundary_write += float(state_bytes)
                    triggered_count += 1
                    continue
        ordinary_selected.append((req_id, u_i))
    return ordinary_selected, boundary_selected, boundary_ops, boundary_write, triggered_count
