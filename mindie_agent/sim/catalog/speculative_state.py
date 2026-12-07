# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime verify-window speculative state and compact-record residency.

[Role]
  One pure geometry for every associative linear-attention family: the active
  verify window decides how many recurrent state slots and compact trajectory
  records are resident.  Capacity, execution metadata and commit accounting
  consume this plan instead of repeating a one-query assumption.

[Invariants]
  * ``q=1`` is identical under both RecoverSSM settings.
  * ``q>1`` without replay keeps ``q*S`` checkpoint slots; with replay it keeps
    ``S`` plus ``max(num_spec + 1, q)*R`` compact records (physical shared
    buffer stride; active write traffic stays ``q``).  The base state is one
    of the ``q`` slots, never an additional copy.
  * Convolution history stays per sequence; the default rollback buffer is
    ``(kernel_history + q - 1) * local_conv_width * conv_element_bytes`` and
    ``q=1`` reproduces the historical size exactly.
  * A declared source state contract may provide separate snapshot/transient
    allocations; they are reported, not silently compressed.

[Timeouts & Locks]
  Pure arithmetic; no I/O or locks.

[Side-Effect Policy]
  Read-only immutable records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from mindie_agent.contracts.reconciliation import Qwen4ExpSyncEvidence
from mindie_agent.sim.catalog.cache_sizes import _ceil_div, exact_element_bytes
from mindie_agent.sim.catalog.config import _float, _int, config_mapping, entry_value
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    is_wire_null,
    parse_json,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

ZERO = 0
ONE = 1
TWO = 2
CORRECTION_BYTES = 4
DEFAULT_RECORD_KG_DTYPE = "bf16"
PHASE_DECODE = "decode"
MODE_SINGLE = "single_query"
MODE_CHECKPOINT = "checkpoint_slots"
MODE_REPLAY = "replay_records"
LINEAR_ATTENTION_KINDS = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})


@dataclass(frozen=True)
class SpeculativeStatePlan:
    """Resident state/record bytes for one layer's active verify window."""

    query_tokens: int
    state_slots: int
    recurrent_bytes: float
    conv_bytes: float
    replay_bytes: float
    transient_bytes: float
    mode: str

    @property
    def total_bytes(self) -> float:
        return float(self.recurrent_bytes + self.conv_bytes
                     + self.replay_bytes + self.transient_bytes)

    def to_dict(self) -> JsonObject:
        return {
            "query_tokens": int(self.query_tokens),
            "state_slots": int(self.state_slots),
            "recurrent_bytes": float(self.recurrent_bytes),
            "conv_bytes": float(self.conv_bytes),
            "replay_bytes": float(self.replay_bytes),
            "transient_bytes": float(self.transient_bytes),
            "total_bytes": self.total_bytes,
            "mode": self.mode,
        }


KDA_PARALLEL_AXIS = "tp_x_pcp"
KDA_TP_ONLY_AXIS = "tp"
NON_NEURAL_SPEC_METHODS = frozenset({"none", "ngram", "ngram_gpu"})


_DEFAULT_RUNTIME = Software()

def kda_state_shards(layer: LayerPlan, parallel: ParallelSpec, runtime: Software = _DEFAULT_RUNTIME) -> int:
    """Canonical extra KDA state shard multiplier (PCP unless the runtime selects TP)."""
    if layer.attention != "kda":
        return ONE
    axis = str(entry_value(runtime.metadata, "kda_parallel_axis").value_or("")).strip().lower()
    return ONE if axis == KDA_TP_ONLY_AXIS else max(ONE, parallel.pcp)


def kda_total_state_shards(layer: LayerPlan, parallel: ParallelSpec, runtime: Software = _DEFAULT_RUNTIME) -> int:
    """Canonical total KDA state shards ``tp * kda_state_shards(...)``."""
    tp = max(ONE, int(parallel.tp or ONE))
    return tp * kda_state_shards(layer, parallel, runtime)


def gdn_record_head_bytes(dk: int, dv: int) -> int:
    """Per-token per-head GDN compact replay record: FP32 ``(k + v + beta) = (dk + dv + 1) * 4 B``."""
    return (int(dk) + int(dv) + ONE) * CORRECTION_BYTES


def _local_heads(layer: LayerPlan, parallel: ParallelSpec, shards: int = 1) -> int:
    heads = int(layer.linear_value_heads
                or layer.linear_heads or 1)
    tp = max(1, int(parallel.tp)) * max(1, int(shards))
    if heads % tp != 0:
        raise ModelingError(f"linear_state_heads_not_divisible_by_tp:{heads}%{tp}")
    return max(1, heads // tp)


def _head_geometry(layer: LayerPlan) -> tuple[int, int]:
    dk = int(layer.linear_key_head_dim
             or layer.linear_head_dim or ONE)
    dv = int(layer.linear_head_dim or ONE)
    return max(ONE, dk), max(ONE, dv)


def record_head_bytes(dk: int, dv: int, kg_dtype: str = DEFAULT_RECORD_KG_DTYPE) -> int:
    """Per-token per-head compact record: FP32 correction + two k/g arrays."""
    return int(dv) * CORRECTION_BYTES + 2 * exact_element_bytes(int(dk), kg_dtype)


def _conv_slice_width(layer: LayerPlan, total_shards: int, local_conv: int, kernel: int) -> int:
    """Exact per-token convolution channel width on this shard."""
    conv_width = int(layer.conv_width or 0)
    if conv_width > 0:
        return _ceil_div(conv_width, total_shards)
    if local_conv <= 0:
        return 0
    history_slots = max(1, kernel - 1)
    if kernel > 1 and local_conv % history_slots != 0 and local_conv % kernel == 0:
        return local_conv // kernel
    return _ceil_div(local_conv, history_slots)


def _configured_spec_proposals(runtime: Software) -> int:
    """Resolve declared speculative draft width matching KDA/scheduler precedence."""
    spec_method = str(entry_value(runtime.metadata, "spec_method").value_or("") or "").strip().lower()
    mode = str(entry_value(runtime.metadata, "draft_mode").value_or("") or "").strip().lower()
    if spec_method == "none" or mode == "none":
        return 0
    non_neural = spec_method in NON_NEURAL_SPEC_METHODS or mode in NON_NEURAL_SPEC_METHODS
    dspark = runtime.dspark
    allow_dspark = (
        dspark.present
        and not non_neural
        and (not spec_method or spec_method in {"dspark", "dflash"})
        and (not mode or mode in {"dspark", "dflash"})
    )
    raw_spec = entry_value(runtime.metadata, "speculative").value_or(JsonNull.NULL)
    if allow_dspark:
        return max(0, int(dspark.value.step_spec().draft_len))
    if not is_wire_null(raw_spec) and raw_spec:
        from mindie_agent.sim.schema.speculative import SpeculativeSpec
        spec_data = parse_json(raw_spec) if isinstance(raw_spec, str) else raw_spec
        return max(0, int(SpeculativeSpec.from_mapping(wire_mapping(spec_data, "speculative")).draft_len))
    pol_method, pol_k = _declared_speculative_policy(runtime)
    if pol_method == "none":
        return 0
    raw_prop = entry_value(runtime.metadata, "draft_proposal_tokens").value_or(JsonNull.NULL)
    if is_wire_null(raw_prop) or raw_prop == "":
        raw_prop = entry_value(runtime.metadata, "num_speculative_tokens").value_or(JsonNull.NULL)
    if not is_wire_null(raw_prop) and raw_prop != "":
        return max(0, wire_integer(raw_prop, "draft_proposal_tokens"))
    return pol_k


def _declared_kernel_record_stride(runtime: Software) -> Slot[int]:
    """Read an explicit RecoverSSM ``record_stride`` override from runtime metadata or kernel options."""
    candidates: list[JsonValue] = []
    declared = entry_value(runtime.metadata, "record_stride").value_or(JsonNull.NULL)
    if not is_wire_null(declared):
        candidates.append(declared)
    for section in ("lowerings", "families", "recipes"):
        table = config_mapping(runtime.kernels.get(section, JsonNull.NULL))
        for key in ("recurrent_scan", "kda_recurrent", "kda_decode", "linear_attention"):
            entry = config_mapping(table.get(key, JsonNull.NULL))
            options = entry.get("options")
            opts = options if isinstance(options, dict) else entry
            val = opts.get("record_stride", JsonNull.NULL)
            if not is_wire_null(val):
                candidates.append(val)
    if not candidates:
        return EMPTY_SLOT
    resolved: list[int] = []
    for raw in candidates:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ModelingError(f"speculative_state_record_stride_invalid:{raw}")
        resolved.append(raw)
    return Slot.of(max(resolved))


def speculative_state_plan(
    model: Slot[ModelSpec], layer: LayerPlan, parallel: ParallelSpec, *, query_tokens: int,
    recover_ssm: bool, capacity_padded: bool, state_contract: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    runtime: Slot[Software] = EMPTY_SLOT, record_stride: Slot[int] = EMPTY_SLOT,
) -> SpeculativeStatePlan:
    """Resolve one layer's active verify-window state/record residency."""
    kind = str(layer.attention)
    if kind not in LINEAR_ATTENTION_KINDS:
        raise ModelingError(f"speculative_state_requires_linear_attention:{kind}")
    q = int(query_tokens)
    if q < 1:
        raise ModelingError(f"speculative_state_query_tokens_invalid:{query_tokens}")
    contract = state_contract.value_or({})
    shards = kda_state_shards(layer, parallel, runtime.value) if runtime.present else kda_state_shards(layer, parallel)
    heads = _local_heads(layer, parallel, shards)
    dk, dv = _head_geometry(layer)
    state_dtype = str(layer.recurrent_state_dtype).strip()
    conv_dtype = str(layer.conv_state_dtype).strip()
    if runtime.present and kind in {"gdn", "kda", "mamba"}:
        from .recurrent_cache import resolve_recurrent_dtypes

        state_dtype, conv_dtype = resolve_recurrent_dtypes(
            Slot.of(layer), mamba_cache_dtype=str(entry_value(runtime.value.metadata, "mamba_cache_dtype").value_or("") or "auto"),
            mamba_ssm_cache_dtype=str(entry_value(runtime.value.metadata, "mamba_ssm_cache_dtype").value_or("") or "auto"),
        )
    if not state_dtype:
        raise ModelingError("linear_attention_recurrent_state_dtype_missing")
    if not conv_dtype:
        raise ModelingError("linear_attention_conv_state_dtype_missing")
    model_act_dtype = (
        model.value.activation_dtype.strip() if model.present else ""
    )
    default_kg_dtype = model_act_dtype or DEFAULT_RECORD_KG_DTYPE
    kg_dtype = str(contract.get("record_kg_dtype") or default_kg_dtype)
    total_shards = max(1, int(parallel.tp)) * shards
    recurrent_elements = _ceil_div(
        int(layer.recurrent_state_elements or 0), total_shards,
    )
    state_bytes = float(exact_element_bytes(recurrent_elements, state_dtype))
    conv_raw = int(layer.conv_state_elements or 0)
    local_conv = _ceil_div(conv_raw, total_shards)
    kernel = max(1, int(layer.conv_kernel or 1))
    slice_width = _conv_slice_width(layer, total_shards, local_conv, kernel)
    default_history = max(1, kernel - 1) if (
        int(layer.conv_width or 0) > 0
        or (local_conv > 0 and local_conv % max(1, kernel - 1) == 0)
    ) else kernel
    history = max(1, _int(contract, "kernel_history", default_history))
    conv_snapshots = _int(contract, "conv_snapshot_slots")
    base_conv_elements = local_conv if history == default_history else slice_width * history
    if conv_snapshots > 0:
        conv_bytes = float(exact_element_bytes(conv_snapshots * base_conv_elements, conv_dtype))
    else:
        rollback_elements = (q - 1) * slice_width if q > 1 else 0
        conv_bytes = float(exact_element_bytes(base_conv_elements + rollback_elements, conv_dtype))
    transient = _float(contract, "transient_bytes")
    resident_slots = q
    if kind == "gdn" and capacity_padded and not recover_ssm:
        resident_slots = max(q, (resolve_speculative_proposals(runtime.value) if runtime.present else 0) + 1)
    if resident_slots <= 1:
        return SpeculativeStatePlan(
            q, 1, state_bytes, conv_bytes, 0, transient, MODE_SINGLE)
    if not recover_ssm:
        declared_slots = _int(contract, "base_state_slots", resident_slots) or resident_slots
        if declared_slots < q:
            raise ModelingError(f"speculative_state_slots_below_verify:{declared_slots}<{q}")
        slots = max(resident_slots, declared_slots)
        return SpeculativeStatePlan(
            q, slots, state_bytes * float(slots), conv_bytes, 0,
            transient, MODE_CHECKPOINT)
    if kind == "gdn":
        record = float(gdn_record_head_bytes(dk, dv) * heads)
    else:
        record = record_head_bytes(dk, dv, kg_dtype) * float(heads)
    record = _float(contract, "record_bytes_per_token", record)
    if record < 0:
        raise ModelingError("speculative_state_record_bytes_invalid")
    explicit_stride = record_stride.value if record_stride.present else contract.get("record_stride", JsonNull.NULL)
    if not is_wire_null(explicit_stride):
        if (isinstance(explicit_stride, bool)
                or not isinstance(explicit_stride, int)
                or explicit_stride < 1):
            raise ModelingError(f"speculative_state_record_stride_invalid:{explicit_stride}")
        stride_slots = max(q, explicit_stride)
    else:
        kernel_stride = _declared_kernel_record_stride(runtime.value) if runtime.present else EMPTY_SLOT
        proposals = _configured_spec_proposals(runtime.value) if runtime.present else 0
        stride_slots = max(q, proposals + 1, kernel_stride.value_or(q))
    return SpeculativeStatePlan(
        q, 1, state_bytes, conv_bytes, record * float(stride_slots),
        transient, MODE_REPLAY)


@dataclass(frozen=True, slots=True)
class Qwen4ExpLengthSyncPlan:
    effective_selector: bool
    init_sync_required: bool
    speculator_class: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "effective_selector": encode(self.effective_selector),
            "init_sync_required": encode(self.init_sync_required),
            "speculator_class": encode(self.speculator_class),
        }

    @property
    def steady_copy_and_wait(self) -> bool:
        return not self.effective_selector

    def bind_evidence(
        self, steady: Qwen4ExpSyncEvidence, *, init: Qwen4ExpSyncEvidence | None = None,
    ) -> Qwen4ExpSyncEvidence:
        """Bind observed initialization and steady producer/consumer windows."""
        if (
            steady.init_sync_observed or steady.init_sync_stream_id or not steady.steady_window_complete
            or steady.effective_selector is not self.effective_selector
            or steady.rank is None or steady.rank < 0 or steady.step_index is None or steady.step_index < 0
        ):
            raise ModelingError("qwen4_exp_requires_complete_steady_window")
        if self.init_sync_required and (
            init is None or not init.init_sync_observed or not init.init_sync_stream_id
            or init.rank != steady.rank or init.steady_window_complete
            or init.steady_copy_bytes or init.steady_copy_stream_id or init.steady_event_id
            or init.steady_consumer_wait_observed or init.steady_consumer_event_id
            or init.steady_exact_snapshot_updated is not None
        ):
            raise ModelingError("qwen4_exp_requires_separate_initialization_sync")
        if self.steady_copy_and_wait:
            if (
                steady.steady_copy_bytes <= 0 or not steady.steady_copy_stream_id or not steady.steady_event_id
                or steady.steady_consumer_event_id != steady.steady_event_id
                or not steady.steady_consumer_wait_observed or steady.steady_exact_snapshot_updated is not True
            ):
                raise ModelingError("qwen4_exp_requires_steady_copy_and_matching_wait")
        else:
            lengths = steady.optimistic_cpu_lengths
            positions = steady.rejection_adjusted_device_positions
            adjusted = steady.rejection_adjusted_device_lengths
            if (
                steady.steady_copy_bytes or steady.steady_copy_stream_id or steady.steady_event_id
                or steady.steady_consumer_wait_observed or steady.steady_consumer_event_id
                or steady.steady_exact_snapshot_updated is not False or not lengths
                or len(lengths) != len(positions) or len(lengths) != len(adjusted)
                or any(not 0 <= pos <= actual <= optimistic
                       for pos, actual, optimistic in zip(positions, adjusted, lengths, strict=True))
            ):
                raise ModelingError("qwen4_exp_requires_steady_skip_and_device_lengths")
        return replace(steady, init_sync_observed=self.init_sync_required,
                       init_sync_stream_id=init.init_sync_stream_id if init is not None and self.init_sync_required else "")


def resolve_qwen4_exp_sync_plan(raw: JsonValue) -> Slot[Qwen4ExpLengthSyncPlan]:
    """Decode the effective stack decision without inventing trace observations."""
    if is_wire_null(raw):
        return EMPTY_SLOT
    decision = wire_mapping(raw, "qwen4_exp_length_sync_invalid")
    branch = decision.get("steady_branch")
    if branch == "none":
        return EMPTY_SLOT
    selector = decision.get("can_skip_cpu_length_sync")
    init = decision.get("init_sync_required")
    speculator = decision.get("speculator_class")
    if (
        decision.get("applies") is not True or not isinstance(selector, bool) or init is not selector
        or not isinstance(speculator, str) or speculator in {"", "none"}
        or branch != ("steady_eligible_no_copy_skip" if selector else "steady_copy_plus_wait")
    ):
        raise ModelingError("qwen4_exp_length_sync_invalid")
    return Slot.of(Qwen4ExpLengthSyncPlan(selector, selector, speculator))


def runtime_recover_ssm(runtime: Software) -> bool:
    """Whether the resolved runtime keeps compact RecoverSSM records."""
    return runtime.recover_ssm or entry_value(runtime.metadata, "recover_ssm").value_or(False) is True


def _declared_speculative_policy(runtime: Software) -> tuple[str, int]:
    """Extract canonical method and proposal count from runtime declarations."""
    fields = runtime.metadata
    contract = entry_value(fields, "speculative_contract").value_or(JsonNull.NULL)
    if isinstance(contract, dict):
        return str(contract.get("spec_method") or "").strip().lower(), max(
            0, _int(contract, "num_speculative_tokens"),
        )
    spine = config_mapping(entry_value(fields, "single_spine").value_or(JsonNull.NULL))
    scenario = config_mapping(spine.get("scenario_contract", JsonNull.NULL))
    policy = config_mapping(scenario.get("speculative_policy", JsonNull.NULL))
    method = str(policy.get("spec_method") or "").strip().lower()
    count = _int(policy, "num_speculative_tokens")
    if method or count > 0:
        return method, max(0, count)
    method = str(entry_value(fields, "spec_method").value_or("")
                 or entry_value(fields, "draft_mode").value_or("")).strip().lower()
    raw_count = entry_value(fields, "num_speculative_tokens").value_or(JsonNull.NULL)
    if is_wire_null(raw_count):
        raw_count = entry_value(fields, "draft_proposal_tokens").value_or(0)
    return method, max(0, wire_integer(raw_count or 0, "num_speculative_tokens"))


def resolve_speculative_proposals(runtime: Software, *, phase: str = PHASE_DECODE) -> int:
    """Resolve declared integer speculative proposal count ``K >= 0`` from runtime contracts."""
    if phase != PHASE_DECODE:
        return 0
    dspark = runtime.dspark
    if dspark.present:
        return max(0, int(dspark.value.step_spec().draft_len))
    method, k_val = _declared_speculative_policy(runtime)
    if method == "none":
        return 0
    return k_val


def resolve_speculative_query_tokens(
    runtime: Software, *, view: Slot[RequestView] = EMPTY_SLOT, tokens_per_seq: Slot[int] = EMPTY_SLOT,
    phase: str = PHASE_DECODE,
) -> int:
    """Resolve the actual verify width from the scheduled view or declared contract."""
    if phase != PHASE_DECODE:
        return ONE
    if view.present:
        width = int(view.value.q_len or ZERO)
        if width < ONE:
            raise ModelingError(f"speculative_state_view_width_invalid:{width}")
        return width
    if tokens_per_seq.present:
        width = tokens_per_seq.value
        if width < ONE:
            raise ModelingError(
                f"speculative_state_tokens_per_seq_invalid:{tokens_per_seq}")
        return width
    return ONE + resolve_speculative_proposals(runtime, phase=phase)
