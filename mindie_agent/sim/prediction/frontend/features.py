# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime/model feature projection for the canonical prediction frontend.

[Role]
  Normalise ``Runtime``/``ParallelSpec``/``QuantSpec`` into the immutable
  ``FeatureConfig`` used by frontend lowering and operator analysis.  Project
  only declared source, normalisation, capture and parallel facts.

[Invariants]
  * Every field is derived from the existing runtime/model records; this is
    not a second user-facing schema.
  * Typed deployment, stack, and MoE communication fields live directly on
    ``FeatureConfig`` without an untyped metadata bag.
  * Two identical declarations project to equal immutable records.
  * No numeric constant is implicit: declared tiles and defaults are named.

[Timeouts & Locks]
  Bounded in-memory projections; zero I/O or locks.

[Side-Effect Policy]
  Returns new immutable records and never mutates the caller's runtime or model.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    TypeAlias,
    TypedDict,
    Unpack,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec


_FeatureValue: TypeAlias = (
    JsonValue | None | Sequence["_FeatureValue"] | Mapping[str, "_FeatureValue"]
)
_FeatureFields: TypeAlias = tuple[tuple[str, JsonValue], ...]


_DEFAULT_MT = 128
_DEFAULT_KV_TILE = 128
_DEFAULT_MC2_CHUNKS = 4
_DEFAULT_MOE_ROWS = 128
_DEFAULT_SPLIT_TARGET = 4096
_DEFAULT_MAX_SPLITS = 8


def _effective_graph_buckets(runtime: Software) -> tuple[int, ...]:
    """Capture sizes selected by the same declared mode as GraphPolicy."""
    if runtime.effective_capture_scope("decode") == "none" and runtime.effective_capture_scope("prefill") == "none":
        return ()
    capture_mode = str(runtime.graph_capture_mode or "").lower()
    keys = runtime.graph_capture_keys or ()
    piecewise = runtime.piecewise_capture_keys or ()
    buckets = runtime.graph_buckets or ()
    if capture_mode == "full" and not runtime.invalid_full_modes:
        return tuple(int(value) for value in (keys or buckets))
    if capture_mode == "piecewise" or capture_mode == "mixed":
        return tuple(int(value) for value in piecewise)
    return tuple(int(value) for value in buckets)


def _feature_cp_plan(value: str) -> str:
    return value if value else "none"


def _machine_aic_cores(machine: Hardware | None) -> int | None:
    """Declared AIC count; structure-only callers retain an unresolved value."""
    dies = machine.dies if machine is not None else ()
    if dies and dies[0].aic_count:
        return int(dies[0].aic_count)
    return None


def _validated_nonneg_int(value: int, error_code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(error_code)
    return value


def _hardware_identity_fields(
    machine: Hardware | None, model: ModelSpec | None,
) -> tuple[str, str, str, str, str, str]:
    if machine is None:
        return "", "", "", "", "", ""
    key = machine.hardware_key or machine.sku or machine.name or ""
    sku = machine.sku or ""
    name = machine.name or ""
    arch = machine.arch_family or ""
    device = sku or key or name
    model_id = model.name if model is not None else ""
    return key, sku, name, arch, device, model_id


class _FeatureOverrides(TypedDict, total=False):
    tp: int
    ep: int
    etp: int
    pp: int
    dp: int
    cp: int
    pcp: int
    cp_plan: str
    activation_dtype: str
    quant_activation_format: str
    weight_dtype: str
    kv_dtype: str
    index_dtype: str
    quant: QuantSpec | None
    graph_buckets: tuple[int, ...]
    multistream_shared_expert: bool
    multistream_kda_proj: bool
    multistream_attention_indexer: bool
    multistream_window_compressed: bool
    moe_recipe: str
    mc2_chunks: int
    lowering_passes: tuple[str, ...]
    final_norm_scope: str
    token_tile: int
    kv_tile: int
    cores: int | None
    moe_row_tile: int
    split_target: int
    max_splits: int
    hardware_key: str
    hardware_sku: str
    hardware_name: str
    arch_family: str
    device: str
    model_identifier: str
    stack_id: str
    feature_track: str
    stack_track: str
    deployment_role: str
    raw_eager: bool
    va_profile_present: bool
    va_profile_name: str
    va_profile_hardware_arch: str
    va_profile_sp: Slot[bool]
    moe_comm_mode: str
    moe_dynamic_comm_enabled: Slot[bool]
    moe_dynamic_default_max_seqs: int
    all2all_backend: str
    enable_fused_mc2: int
    moe_mega_moe_supported: bool
    sp: Slot[bool]
    draft_proposal_tokens: int
    lora: bool
    max_num_batched_tokens: int
    max_num_seqs: int
    max_model_len: int
    kv_block_size: int
    kv_bf16_override: bool
    kv_transfer_connector: str
    kv_transfer_role: str
    kv_transfer_is_consumer: Slot[bool]
    kv_transfer_is_producer: Slot[bool]


@dataclass(frozen=True, slots=True)
class _FeatureConfigFields:
    tp: int = 1
    ep: int = 1
    etp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    pcp: int = 1
    cp_plan: str = "none"
    activation_dtype: str = "bf16"
    quant_activation_format: str = ""
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    index_dtype: str = "int8"
    quant: QuantSpec | None = None
    graph_buckets: tuple[int, ...] = ()
    multistream_shared_expert: bool = False
    multistream_kda_proj: bool = False
    multistream_attention_indexer: bool = False
    multistream_window_compressed: bool = False
    moe_recipe: str = "alltoall"
    mc2_chunks: int = _DEFAULT_MC2_CHUNKS
    lowering_passes: tuple[str, ...] = ("activation_quantization",)
    final_norm_scope: str = "all"
    token_tile: int = _DEFAULT_MT
    kv_tile: int = _DEFAULT_KV_TILE
    cores: int | None = None
    moe_row_tile: int = _DEFAULT_MOE_ROWS
    split_target: int = _DEFAULT_SPLIT_TARGET
    max_splits: int = _DEFAULT_MAX_SPLITS
    hardware_key: str = ""
    hardware_sku: str = ""
    hardware_name: str = ""
    arch_family: str = ""
    device: str = ""
    model_identifier: str = ""
    stack_id: str = ""
    feature_track: str = ""
    stack_track: str = ""
    deployment_role: str = ""
    raw_eager: bool = False
    va_profile_present: bool = False
    va_profile_name: str = ""
    va_profile_hardware_arch: str = ""
    va_profile_sp: Slot[bool] = EMPTY_SLOT
    moe_comm_mode: str = ""
    moe_dynamic_comm_enabled: Slot[bool] = EMPTY_SLOT
    moe_dynamic_default_max_seqs: int = 0
    all2all_backend: str = ""
    enable_fused_mc2: int = 0
    moe_mega_moe_supported: bool = False
    sp: Slot[bool] = EMPTY_SLOT
    draft_proposal_tokens: int = 0
    lora: bool = False
    max_num_batched_tokens: int = 0
    max_num_seqs: int = 0
    max_model_len: int = 0
    kv_block_size: int = 0
    kv_bf16_override: bool = False
    kv_transfer_connector: str = ""
    kv_transfer_role: str = ""
    kv_transfer_is_consumer: Slot[bool] = EMPTY_SLOT
    kv_transfer_is_producer: Slot[bool] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _FeatureConfigInput(_FeatureConfigFields):
    def __post_init__(self) -> None:
        for name, value in (("tp", self.tp), ("ep", self.ep), ("etp", self.etp),
                            ("pp", self.pp), ("dp", self.dp), ("cp", self.cp), ("pcp", self.pcp)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelingError(f"feature_parallel_invalid:{name}")
        tiles = (("token_tile", self.token_tile), ("kv_tile", self.kv_tile),
                 ("moe_row_tile", self.moe_row_tile), ("split_target", self.split_target),
                 ("max_splits", self.max_splits))
        core_tile = (("cores", self.cores),) if self.cores is not None else ()
        for name, value in tiles + core_tile:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelingError(f"feature_tile_invalid:{name}")
        for dtype in (self.activation_dtype, self.weight_dtype, self.kv_dtype, self.index_dtype):
            dtype_bytes(dtype)
        if self.quant_activation_format:
            dtype_bytes(self.quant_activation_format)
        if self.final_norm_scope not in {"all", "selected"}:
            raise ModelingError("feature_final_norm_scope_invalid")
        if self.cp_plan not in {"none", "dcp", "dsa_cp", "pcp", "pcp_dcp"}:
            raise ModelingError(f"feature_cp_plan_invalid:{self.cp_plan}")
        if self.moe_recipe not in {"allgather", "alltoall", "mc2", "tp_join_reduce",
                                   "local_expert_reduce"}:
            raise ModelingError(f"feature_moe_recipe_invalid:{self.moe_recipe}")
        if self.mc2_chunks < 1:
            raise ModelingError("feature_mc2_chunks_invalid")
        _FeatureConfigFields.__init__(
            self, tp=self.tp, ep=self.ep, etp=self.etp, pp=self.pp, dp=self.dp, cp=self.cp, pcp=self.pcp,
            cp_plan=self.cp_plan, activation_dtype=self.activation_dtype,
            quant_activation_format=self.quant_activation_format, weight_dtype=self.weight_dtype,
            kv_dtype=self.kv_dtype, index_dtype=self.index_dtype, quant=self.quant,
            graph_buckets=tuple(sorted(set(self.graph_buckets))),
            multistream_shared_expert=self.multistream_shared_expert, multistream_kda_proj=self.multistream_kda_proj,
            multistream_attention_indexer=self.multistream_attention_indexer,
            multistream_window_compressed=self.multistream_window_compressed, moe_recipe=self.moe_recipe,
            mc2_chunks=self.mc2_chunks, lowering_passes=tuple(self.lowering_passes),
            final_norm_scope=self.final_norm_scope, token_tile=self.token_tile, kv_tile=self.kv_tile,
            cores=self.cores, moe_row_tile=self.moe_row_tile, split_target=self.split_target,
            max_splits=self.max_splits, hardware_key=self.hardware_key, hardware_sku=self.hardware_sku,
            hardware_name=self.hardware_name, arch_family=self.arch_family, device=self.device,
            model_identifier=self.model_identifier, stack_id=self.stack_id, feature_track=self.feature_track,
            stack_track=self.stack_track, deployment_role=self.deployment_role, raw_eager=self.raw_eager,
            va_profile_present=self.va_profile_present, va_profile_name=self.va_profile_name,
            va_profile_hardware_arch=self.va_profile_hardware_arch, va_profile_sp=self.va_profile_sp,
            moe_comm_mode=self.moe_comm_mode, moe_dynamic_comm_enabled=self.moe_dynamic_comm_enabled,
            moe_dynamic_default_max_seqs=self.moe_dynamic_default_max_seqs, all2all_backend=self.all2all_backend,
            enable_fused_mc2=self.enable_fused_mc2, moe_mega_moe_supported=self.moe_mega_moe_supported,
            sp=self.sp, draft_proposal_tokens=self.draft_proposal_tokens, lora=self.lora,
            max_num_batched_tokens=self.max_num_batched_tokens, max_num_seqs=self.max_num_seqs,
            max_model_len=self.max_model_len, kv_block_size=self.kv_block_size,
            kv_bf16_override=self.kv_bf16_override, kv_transfer_connector=self.kv_transfer_connector,
            kv_transfer_role=self.kv_transfer_role, kv_transfer_is_consumer=self.kv_transfer_is_consumer,
            kv_transfer_is_producer=self.kv_transfer_is_producer,
        )


class FeatureConfig(_FeatureConfigInput):
    """Normalized runtime and model declarations with implementation tiles."""

    __slots__ = ()

    @property
    def declarations(self) -> _FeatureFields:
        """Project typed ``FeatureConfig`` fields as sorted pairs for ``MoeSelectionFeatures`` callers."""
        fields: JsonObject = {}
        if self.hardware_key:
            fields["hardware_key"] = self.hardware_key
        if self.hardware_sku:
            fields["hardware_sku"] = self.hardware_sku
        if self.hardware_name:
            fields["hardware_name"] = self.hardware_name
        if self.arch_family:
            fields["arch_family"] = self.arch_family
        if self.device:
            fields["device"] = self.device
        if self.model_identifier:
            fields["model_identifier"] = self.model_identifier
        if self.stack_id:
            fields["stack_id"] = self.stack_id
        if self.feature_track:
            fields["feature_track"] = self.feature_track
        if self.stack_track:
            fields["stack_track"] = self.stack_track
        if self.deployment_role:
            fields["deployment_role"] = self.deployment_role
        if self.raw_eager:
            fields["raw_eager"] = True
        if self.va_profile_present:
            va_profile: JsonObject = {}
            if self.va_profile_name:
                va_profile["name"] = self.va_profile_name
            if self.va_profile_hardware_arch:
                va_profile["hardware_arch"] = self.va_profile_hardware_arch
            if self.va_profile_sp.present:
                va_profile["sp"] = self.va_profile_sp.value
            fields["va_profile"] = va_profile
        if self.moe_comm_mode:
            fields["moe_comm_mode"] = self.moe_comm_mode
        if self.moe_dynamic_comm_enabled.present:
            fields["moe_dynamic_comm_enabled"] = self.moe_dynamic_comm_enabled.value
        if self.moe_dynamic_default_max_seqs > 0:
            fields["moe_dynamic_default_max_seqs"] = self.moe_dynamic_default_max_seqs
        if self.all2all_backend:
            fields["all2all_backend"] = self.all2all_backend
        if self.enable_fused_mc2:
            fields["enable_fused_mc2"] = self.enable_fused_mc2
        if self.moe_mega_moe_supported:
            fields["moe_mega_moe_supported"] = True
        if self.sp.present:
            fields["sp"] = self.sp.value
        if self.draft_proposal_tokens > 0:
            fields["draft_proposal_tokens"] = self.draft_proposal_tokens
        if self.lora:
            fields["lora"] = True
        if self.max_num_batched_tokens > 0:
            fields["max_num_batched_tokens"] = self.max_num_batched_tokens
        if self.max_num_seqs > 0:
            fields["max_num_seqs"] = self.max_num_seqs
        if self.max_model_len > 0:
            fields["max_model_len"] = self.max_model_len
        if self.kv_block_size > 0:
            fields["kv_block_size"] = self.kv_block_size
        if self.kv_bf16_override:
            fields["kv_bf16_override"] = 1
        if (
            self.kv_transfer_connector
            or self.kv_transfer_role
            or self.kv_transfer_is_consumer.present
            or self.kv_transfer_is_producer.present
        ):
            xfer: JsonObject = {}
            if self.kv_transfer_connector:
                xfer["kv_connector"] = self.kv_transfer_connector
            if self.kv_transfer_role:
                xfer["kv_role"] = self.kv_transfer_role
            if self.kv_transfer_is_consumer.present:
                xfer["is_kv_consumer"] = self.kv_transfer_is_consumer.value
            if self.kv_transfer_is_producer.present:
                xfer["is_kv_producer"] = self.kv_transfer_is_producer.value
            fields["kv_transfer_config"] = xfer
        return tuple(sorted(fields.items()))

    @property
    def activation_format(self) -> str:
        declared = self.quant_activation_format or self.activation_dtype
        if not declared:
            raise ModelingError("feature_activation_dtype_required")
        return declared

    @property
    def world_size(self) -> int:
        return self.dp * self.pp * self.tp * self.pcp

    @property
    def etp_width(self) -> int:
        return max(1, self.etp)

    @property
    def max_bucket(self) -> int:
        return max(self.graph_buckets) if self.graph_buckets else 0

    def project(
        self, *, tp: int = 0, dp: int = 0, ep: int = 0, pp: int = 0,
        cores: int | None = None, graph_buckets: Iterable[int] | None = None,
        kv_dtype: str = "", kv_bf16_override: bool = False,
    ) -> FeatureConfig:
        tp_v, dp_v = max(1, tp or self.tp), max(1, dp or self.dp)
        ep_v = max(1, int(ep or self.ep))
        etp_v = (
            tp_v if ep_v <= 1
            else (tp_v // ep_v if ep_v <= tp_v and tp_v % ep_v == 0 else 1)
        )
        updates: _FeatureOverrides = dict(
            tp=tp_v, dp=dp_v, ep=ep_v, etp=etp_v, pp=max(1, pp or self.pp),
            graph_buckets=(
                tuple(self.graph_buckets)
                if graph_buckets is None or not tuple(graph_buckets)
                else tuple(graph_buckets)
            ),
            kv_bf16_override=self.kv_bf16_override or kv_bf16_override,
        )
        if cores is not None and cores > 0:
            updates["cores"] = int(cores)
        if kv_dtype:
            updates["kv_dtype"] = kv_dtype
        return replace(self, **updates)

    @classmethod
    def from_runtime(
        cls, runtime: Software, model: ModelSpec | None = None, *, machine: Hardware | None = None,
    ) -> FeatureConfig:
        parallel = runtime.parallel if runtime is not None else ParallelSpec()
        if not isinstance(parallel, ParallelSpec):
            raise ModelingError("feature_parallel_record_invalid")
        quant = model.quant.value if model is not None and model.quant.present else None
        declared_etp = int(parallel.etp or 0)
        if declared_etp < 1:
            declared_etp = (
                parallel.tp if parallel.ep <= 1
                else (parallel.tp // parallel.ep if parallel.ep <= parallel.tp and parallel.tp % parallel.ep == 0 else 1)
            )
        hw_key, hw_sku, hw_name, hw_arch, hw_dev, model_id = _hardware_identity_fields(machine, model)
        ctx = runtime.stack_context
        sharding = runtime.sharding_overrides
        exec_ov = runtime.execution_overrides
        spine = runtime.spine_contract.value if runtime.spine_contract.present else None
        stack_id = ctx.stack_id or (spine.stack_id if spine is not None else "")
        stack_track = ctx.stack_track or (spine.stack_track if spine is not None else "")
        deployment_role = ctx.deployment_role or (spine.deployment_mode if spine is not None else "")
        raw_eager = ctx.raw_eager or (spine is not None and spine.stack_track == "eager")
        arch_family = hw_arch if hw_arch else ctx.target_arch
        hardware_sku = hw_sku if hw_sku else ctx.hardware_sku
        draft_tokens = runtime.speculative_input.draft_proposal_count
        if draft_tokens <= 0 and runtime.dspark.present:
            draft_tokens = runtime.dspark.value.draft_len
        enable_fused_mc2 = runtime.resolved_moe_comm.value.enable_fused_mc2 if runtime.resolved_moe_comm.present else 0
        mega_moe = (
            runtime.resolved_moe_comm.value.mega_moe_supported if runtime.resolved_moe_comm.present else False
        )
        kv_block_size = _validated_nonneg_int(runtime.kv_block_size, "kv_block_size_invalid")
        max_model_len = _validated_nonneg_int(runtime.max_model_len, "max_model_len_invalid")
        max_batched = _validated_nonneg_int(runtime.max_num_batched_tokens, "runtime_max_num_batched_tokens_invalid")
        max_seqs = _validated_nonneg_int(runtime.max_num_seqs, "runtime_max_num_seqs_invalid")
        lora_active = exec_ov.lora.present and (exec_ov.lora.value.max_loras > 0 or exec_ov.lora.value.active_loras > 0)
        xfer = exec_ov.kv_transfer_config.value if exec_ov.kv_transfer_config.present else None
        fields: _FeatureOverrides = dict(
            tp=parallel.tp, ep=parallel.ep, etp=declared_etp,
            pp=parallel.pp, dp=parallel.dp, cp=parallel.cp, pcp=parallel.pcp,
            cp_plan=_feature_cp_plan(parallel.cp_plan),
            activation_dtype=model.activation_dtype if model else "bf16",
            quant_activation_format=(
                str(quant.activation_format) if quant is not None and quant.activation_format else ""
            ),
            weight_dtype=model.weight_dtype if model else "bf16",
            kv_dtype=(
                (str(quant.kv_dtype or "") if quant else "")
                or (model.kv_dtype if model else "bf16")
            ),
            quant=quant,
            graph_buckets=_effective_graph_buckets(runtime),
            multistream_shared_expert=bool(runtime.multistream_overlap_shared_expert),
            multistream_kda_proj=False,
            multistream_attention_indexer=False,
            multistream_window_compressed=False,
            moe_recipe=str(runtime.moe_recipe),
            mc2_chunks=int(runtime.mc2_chunks),
            lowering_passes=tuple(runtime.lowering_passes),
            final_norm_scope=str(runtime.final_norm_scope),
            cores=_machine_aic_cores(machine),
            hardware_key=hw_key,
            hardware_sku=hardware_sku,
            hardware_name=hw_name,
            arch_family=arch_family,
            device=hw_dev,
            model_identifier=model_id,
            stack_id=stack_id,
            feature_track=ctx.feature_track,
            stack_track=stack_track,
            deployment_role=deployment_role,
            raw_eager=raw_eager,
            va_profile_present=ctx.va_profile_present,
            va_profile_name=ctx.va_profile_name,
            va_profile_hardware_arch=ctx.va_profile_hardware_arch,
            va_profile_sp=ctx.va_profile_sp,
            moe_comm_mode=sharding.moe_comm_mode,
            moe_dynamic_comm_enabled=sharding.moe_dynamic_comm_enabled,
            moe_dynamic_default_max_seqs=sharding.moe_dynamic_default_max_seqs,
            all2all_backend=sharding.all2all_backend,
            enable_fused_mc2=enable_fused_mc2,
            moe_mega_moe_supported=mega_moe,
            sp=sharding.sp_enabled,
            draft_proposal_tokens=draft_tokens,
            lora=lora_active,
            max_num_batched_tokens=max_batched,
            max_num_seqs=max_seqs,
            max_model_len=max_model_len,
            kv_block_size=kv_block_size,
            kv_transfer_connector=xfer.kv_connector if xfer is not None else "",
            kv_transfer_role=xfer.kv_role if xfer is not None else "",
            kv_transfer_is_consumer=xfer.is_kv_consumer if xfer is not None else EMPTY_SLOT,
            kv_transfer_is_producer=xfer.is_kv_producer if xfer is not None else EMPTY_SLOT,
        )
        if quant is not None:
            fields["index_dtype"] = quant.index_dtype
        return cls(**fields)

    @classmethod
    def from_model(
        cls, model: ModelSpec, *, machine: Hardware | None = None, **overrides: Unpack[_FeatureOverrides],
    ) -> FeatureConfig:
        quant = model.quant.value if model.quant.present else None
        hw_key, hw_sku, hw_name, hw_arch, hw_dev, model_id = _hardware_identity_fields(machine, model)
        cp_override = int(overrides["cp"]) if "cp" in overrides else 1
        cp_plan_val = str(overrides["cp_plan"]) if "cp_plan" in overrides else ("dcp" if cp_override > 1 else "none")
        base: _FeatureOverrides = dict(
            activation_dtype=model.activation_dtype,
            quant_activation_format=(
                str(quant.activation_format) if quant is not None and quant.activation_format else ""
            ),
            weight_dtype=model.weight_dtype,
            kv_dtype=(quant.kv_dtype if quant else "") or model.kv_dtype,
            quant=quant,
            cp_plan=cp_plan_val,
            hardware_key=hw_key,
            hardware_sku=hw_sku,
            hardware_name=hw_name,
            arch_family=hw_arch,
            device=hw_dev,
            model_identifier=model_id,
        )
        if quant is not None:
            base["index_dtype"] = quant.index_dtype
        base.setdefault("cores", _machine_aic_cores(machine))
        if "etp" not in overrides:
            tp = int(overrides["tp"]) if "tp" in overrides else 1
            ep = int(overrides["ep"]) if "ep" in overrides else 1
            base["etp"] = (
                (tp if ep <= 1 else (tp // ep if ep <= tp and tp % ep == 0 else 1))
                if tp > 0 else 1
            )
        base.update(overrides)
        for name, dtype in (("activation_dtype", base["activation_dtype"]),
                            ("weight_dtype", base["weight_dtype"]), ("kv_dtype", base["kv_dtype"])):
            if not dtype:
                raise ModelingError(f"feature_dtype_required:{name}")
        return cls(**base)

    def with_parallel(self, parallel: ParallelSpec) -> FeatureConfig:
        eff_etp = min(self.etp, parallel.tp) if parallel.tp > 0 else self.etp
        return replace(
            self, tp=parallel.tp, ep=parallel.ep, pp=parallel.pp,
            dp=parallel.dp, cp=parallel.cp, pcp=parallel.pcp,
            etp=eff_etp, cp_plan=str(parallel.cp_plan),
        )


__all__ = ["FeatureConfig"]

_ENV_MACHINE = 2
_ENV_MODEL = 0
_ENV_FEATURES = 4
_ENV_RUNTIME = 1
FINAL_LAYER = -1
_ENV_REPLICA = 3

SERVICE_FAMILIES = frozenset({"sampling", "acceptance", "token_commit"})
_TRIGGERS = {
    "sampling": "per_invocation",
    "acceptance": "per_invocation_when_proposals",
    "token_commit": "per_request_per_invocation",
}


def mark_analytical_runtime(
    runtime: Software, selections: Iterable[Mapping[str, _FeatureValue]] | None,
) -> Software:
    """Retain policy-resolved analytical decisions on the immutable runtime."""
    names = {
        str(record["selector"])
        for record in (selections or ())
        if "coverage" in record and record["coverage"] == "analytical_semantic_work"
        and "selector" in record and record["selector"] is not None
    }
    names.discard("")
    if not names:
        return runtime
    previous = runtime.execution_overrides.analytical_implementations
    merged = tuple(sorted(set(previous) | names))
    updated_exec = replace(runtime.execution_overrides, analytical_implementations=merged)
    return replace(runtime, execution_overrides=updated_exec)


ANALYTICAL_SELECTIONS = "analytical_implementations"
