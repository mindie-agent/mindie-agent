# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified hardware-usable operator ABI contracts (CANN and non-CANN backends).

[Role] Define immutable L0 ABI query, probed-entry, support-verdict, and sealed
  catalog-snapshot contracts covering every Ascend hardware-usable operator
  backend: CANN packages (``cann_aclnn``, ``hccl_mc2``) AND non-CANN packages
  (``ascend_custom_ops``, ``triton``, ``torch_npu``, ``catlass``,
  ``third_party_wheel``), plus open target-synthesis backends (``tilelang``,
  ``ascendc``, ``catlass``).
[Invariants] Zero default-admit or empty-set wildcards. Every on-device entry
  carries explicit ``available_on_device``, backend kind, symbol/kernel, arch,
  stack/CANN version, role, jointly constrained ``dtype_tuple``, algebraic
  ``shape_constraints``, and ``source_ref`` provenance. Zero runtime
  uncalibrated states or enums exist here.
[Timeouts & Locks] Pure immutable validation and SHA-256 hashing; no I/O,
  device calls, or locks.
[Side-Effect Policy] Strictly frozen dataclasses; zero global mutation.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_invocation import L1_BACKEND_KINDS, L1BackendKind
from mindie_agent.contracts.abi_registry.symbols import CANN_API_BACKEND
from mindie_agent.contracts.cann_abi import CannVersionSpec, cann_version_in_window
from mindie_agent.contracts.stage_e_admission import is_valid_nonzero_sha256
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DeclaredLaunchPortContract,
    SocArchId,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import encode_json, slot_wire_value

from .common import ModelingError
from .datapath import SourceRef
from .stack_contracts import STACK_TRACKS, StackTrack

ABI_CATALOG_SCHEMA = "mindie-sim.abi-catalog/1"
ABI_MATRIX_SCHEMA = "mindie-sim.abi-catalog/2"
SHA256_HEX_LENGTH = 64

# Keep wire labels as strings for durable ABI records and legacy callers.
SocArch: TypeAlias = str
SOC_ARCHS: frozenset[SocArch] = frozenset({"A2", "A3", "A5"})
_CANN_L1_BACKEND = L1BackendKind(CANN_API_BACKEND)


def validate_soc_arch(value: SocArch, code: str) -> SocArch:
    """Validate a wire architecture label independently of the live registry."""
    try:
        return SocArchId(value).value
    except ModelingError as exc:
        raise ModelingError(f"{code}:{value!r}") from exc


AbiBackendKind: TypeAlias = Literal[
    "cann_aclnn",
    "ascend_custom_ops",
    "vllm_ascend_csrc",
    "triton",
    "triton_ascend",
    "torch_npu",
    "catlass",
    "third_party_wheel",
    "hccl_mc2",
    "tilelang",
    "tilelang_pto",
    "ascendc",
    "logical",
]
CANN_PACKAGE_ABI_BACKENDS: frozenset[AbiBackendKind] = frozenset({
    CANN_API_BACKEND,
    "hccl_mc2",
})
NON_CANN_ABI_BACKENDS: frozenset[AbiBackendKind] = frozenset({
    "ascend_custom_ops",
    "vllm_ascend_csrc",
    "triton",
    L1BackendKind.TRITON_ASCEND.value,
    "torch_npu",
    "catlass",
    "third_party_wheel",
})
HARDWARE_USABLE_ABI_BACKENDS: frozenset[AbiBackendKind] = (
    CANN_PACKAGE_ABI_BACKENDS | NON_CANN_ABI_BACKENDS
)
OPEN_SYNTHESIS_ABI_BACKENDS: frozenset[AbiBackendKind] = frozenset({
    "tilelang",
    L1BackendKind.TILELANG_PTO.value,
    "ascendc",
    "catlass",
})
ABI_BACKEND_KINDS: frozenset[AbiBackendKind] = (
    HARDWARE_USABLE_ABI_BACKENDS | OPEN_SYNTHESIS_ABI_BACKENDS | frozenset({"logical"})
)

_L1_BACKEND_BY_ABI_KIND: dict[str, L1BackendKind] = {
    _CANN_L1_BACKEND: _CANN_L1_BACKEND,
    "torch_npu": _CANN_L1_BACKEND,
    "catlass": _CANN_L1_BACKEND,
    "ascendc": _CANN_L1_BACKEND,
    "ascend_custom_ops": L1BackendKind.CUSTOM_CSRC,
    L1BackendKind.CUSTOM_CSRC: L1BackendKind.CUSTOM_CSRC,
    "third_party_wheel": L1BackendKind.CUSTOM_CSRC,
    "triton": L1BackendKind.TRITON_ASCEND,
    L1BackendKind.TRITON_ASCEND: L1BackendKind.TRITON_ASCEND,
    "tilelang": L1BackendKind.TILELANG_PTO,
    L1BackendKind.TILELANG_PTO: L1BackendKind.TILELANG_PTO,
    "hccl_mc2": L1BackendKind.COMM_FABRIC_OFFLOAD,
}
_OFFLOAD_ABI_MARKERS = (
    "memfabric", "swapblocksbatch", "kvoffload", "commfabricoffload",
    "offloadkv", "offloadmoe", "offloadsparsecopy", "offloadentrygather",
)


def resolve_l1_backend_kind(
    backend_kind: AbiBackendKind, *, role: str = "", abi_id: str = "", symbol: str = "",
) -> L1BackendKind:
    """Classify an executable ABI, including transfers exported by a compute backend."""
    backend = _L1_BACKEND_BY_ABI_KIND.get(backend_kind)
    if backend is None:
        raise ModelingError(f"unmappable_l1_backend_kind:{backend_kind!r}")
    names = (value.casefold().replace("-", "").replace("_", "") for value in (role, abi_id, symbol))
    if any(marker in name for name in names for marker in _OFFLOAD_ABI_MARKERS):
        return L1BackendKind.COMM_FABRIC_OFFLOAD
    return backend

RegionBackendTarget: TypeAlias = Literal[
    "cann_aclnn",
    "ascend_custom_ops",
    "vllm_ascend_csrc",
    "triton",
    "triton_ascend",
    "torch_npu",
    "catlass",
    "third_party_wheel",
    "hccl_mc2",
    "tilelang",
    "tilelang_pto",
    "ascendc",
]
REGION_BACKEND_TARGETS: frozenset[str] = (
    HARDWARE_USABLE_ABI_BACKENDS | OPEN_SYNTHESIS_ABI_BACKENDS
)

FusionTier: TypeAlias = Literal[
    "K1_shipping",
    "K1_proposed_pr",
    "K2_epilogue",
    "K3_dsl_pipeline",
]
FUSION_TIERS: frozenset[str] = frozenset({
    "K1_shipping",
    "K1_proposed_pr",
    "K2_epilogue",
    "K3_dsl_pipeline",
})

RankPlacement: TypeAlias = Literal[
    "local",
    "hccs_single_node",
    "hccs_supernode_a3",
    "a2_switched_multinode",
    "ub_ccu_intramachine",
    "ub_aicpu_supernode",
    "urma_cross_supernode",
    "layered_ub_roce",
    "roce_flat_cross_node",
]
RANK_PLACEMENTS: frozenset[RankPlacement] = frozenset({
    "local",
    "hccs_single_node",
    "hccs_supernode_a3",
    "a2_switched_multinode",
    "ub_ccu_intramachine",
    "ub_aicpu_supernode",
    "urma_cross_supernode",
    "layered_ub_roce",
    "roce_flat_cross_node",
})

AbiVerdictStatus: TypeAlias = Literal[
    "admitted_shipping",
    "admitted_proposed_pr",
    "rejected_abi",
    "custom_synthesis",
]
ABI_VERDICT_STATUSES: frozenset[str] = frozenset({
    "admitted_shipping",
    "admitted_proposed_pr",
    "rejected_abi",
    "custom_synthesis",
})

ModelScope: TypeAlias = Literal["target", "draft"]
MODEL_SCOPES: frozenset[ModelScope] = frozenset({"target", "draft"})

OperandLayout: TypeAlias = Literal[
    "ND",
    "FRACTAL_NZ",
    "FRACTAL_NZ_C0_32",
    "FRACTAL_NZ_C0_16",
    "FRACTAL_NZ_C0_4",
    "FRACTAL_NZ_C0_2",
    "PA_BBND",
    "PA_NZ",
    "TND",
    "N2TGD",
]
OPERAND_LAYOUTS: frozenset[str] = frozenset({
    "ND",
    "FRACTAL_NZ",
    "FRACTAL_NZ_C0_32",
    "FRACTAL_NZ_C0_16",
    "FRACTAL_NZ_C0_4",
    "FRACTAL_NZ_C0_2",
    "PA_BBND",
    "PA_NZ",
    "TND",
    "N2TGD",
})

MlaVariantKind: TypeAlias = Literal["none", "latent_mla", "latent_mqa"]
MLA_VARIANT_KINDS: frozenset[str] = frozenset({"none", "latent_mla", "latent_mqa"})

ManifestEntryTrack: TypeAlias = Literal["merged", "unmerged_pr"]
MANIFEST_ENTRY_TRACKS: frozenset[ManifestEntryTrack] = frozenset({"merged", "unmerged_pr"})

DeclaredCoreType: TypeAlias = Literal["AIC", "AIV", "MIX", "HCCL", "AICPU"]
TupleCoreType: TypeAlias = Literal["", "AIC", "AIV", "MIX", "HCCL", "AICPU"]
TUPLE_CORE_TYPES: frozenset[TupleCoreType] = frozenset({"", "AIC", "AIV", "MIX", "HCCL", "AICPU"})


def _req_str(value: JsonValue, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


def _int_val(value: JsonValue, code: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"{code}:{value!r}")
    if value < minimum:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _int_tuple(values: Sequence[int], code: str, *, minimum: int = 0) -> tuple[int, ...]:
    return tuple(_int_val(v, code, minimum=minimum) for v in values)


def _str_tuples(
    values: Sequence[Sequence[str]], code: str,
) -> tuple[tuple[str, ...], ...]:
    out: list[tuple[str, ...]] = []
    for row in values:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ModelingError(code)
        items = tuple(_req_str(item, code) for item in row)
        if not items:
            raise ModelingError(code)
        out.append(items)
    return tuple(out)


def _sha256_canonical(payload: JsonObject) -> str:
    encoded = encode_json(payload, ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_sha256(value: str, code: str) -> str:
    if not is_valid_nonzero_sha256(value):
        raise ModelingError(f"{code}:{value!r}")
    return value


def _validate_nonempty_source_ref(ref: SourceRef, code: str) -> None:
    if not isinstance(ref, SourceRef):
        raise ModelingError(code)
    for field_name, val in (
        ("repository", ref.repository),
        ("revision", ref.revision),
        ("relative_path", ref.relative_path),
        ("source_sha256", ref.source_sha256),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ModelingError(f"{code}:{field_name}_required")
    _validate_sha256(ref.source_sha256, f"{code}:source_sha256_invalid")


def _validate_bounds_pair(pair: Sequence[int], code: str) -> tuple[int, int]:
    vals = _int_tuple(pair, code, minimum=0)
    if len(vals) != 2 or (vals[1] > 0 and vals[1] < vals[0]):
        raise ModelingError(f"{code}:{vals!r}")
    return (vals[0], vals[1])


@dataclass(frozen=True, slots=True)
class OperandPortSig:
    """Exact per-port tensor contract derived from resolved LogicalOpNode / PhysicalKernelOp bindings."""

    role: str
    dtype: str
    layout: OperandLayout
    transposed: bool
    shape: tuple[int, ...]
    quant_mode: str
    group_shape: tuple[int, ...]
    scale_dtype: str
    scale_shape: tuple[int, ...]

    @classmethod
    def create(
        cls,
        role: str,
        dtype: str,
        layout: OperandLayout,
        transposed: bool,
        shape: tuple[int, ...],
        quant_mode: str,
        group_shape: tuple[int, ...],
        scale_dtype: str,
        scale_shape: tuple[int, ...],
    ) -> OperandPortSig:
        role = _req_str(role, "operand_port_role_required")
        dtype = _req_str(dtype, "operand_port_dtype_required").lower()
        if layout not in OPERAND_LAYOUTS:
            raise ModelingError(f"operand_port_layout_invalid:{layout!r}")
        if not isinstance(transposed, bool):
            raise ModelingError("operand_port_transposed_invalid")
        shape = _int_tuple(shape, "operand_port_shape_invalid", minimum=0)
        quant_mode = _req_str(quant_mode, "operand_port_quant_mode_required").lower()
        group_shape = _int_tuple(group_shape, "operand_port_group_shape_invalid", minimum=1)
        scale_dtype = _req_str(scale_dtype, "operand_port_scale_dtype_required").lower()
        scale_shape = _int_tuple(scale_shape, "operand_port_scale_shape_invalid", minimum=0)
        return cls(
            role=role,
            dtype=dtype,
            layout=layout,
            transposed=transposed,
            shape=shape,
            quant_mode=quant_mode,
            group_shape=group_shape,
            scale_dtype=scale_dtype,
            scale_shape=scale_shape,
        )

    def to_dict(self) -> JsonObject:
        return {
            "role": self.role,
            "dtype": self.dtype,
            "layout": self.layout,
            "transposed": self.transposed,
            "shape": list(self.shape),
            "quant_mode": self.quant_mode,
            "group_shape": list(self.group_shape),
            "scale_dtype": self.scale_dtype,
            "scale_shape": list(self.scale_shape),
        }


@dataclass(frozen=True, slots=True)
class AbiShapeConstraints:
    """Pure algebraic legality constraints from C++/Triton tiling and CheckParams."""

    k_min: int = 0
    k_max_exclusive: int = 0
    n_max_inclusive: int = 0
    require_even_n: bool = False
    require_even_k_for_fp4: bool = False
    require_even_n_for_fp4_transb: bool = False
    require_m_divisible_by_ws: bool = False
    max_comm_bytes_formula: str = "none"
    hidden_allowed_set: frozenset[int] = frozenset()
    hidden_range: tuple[int, int] = (0, 0)
    hidden_divisibility: int = 0
    inter_min: int = 0
    inter_max: int = 0
    inter_divisibility: int = 0
    topk_range: tuple[int, int] = (0, 0)
    max_shared_experts_per_rank: int = -1
    head_dim_allowed_set: frozenset[int] = frozenset()
    rope_dim_allowed_set: frozenset[int] = frozenset()
    kv_heads_allowed_set: frozenset[int] = frozenset()
    max_experts: int = 0
    required_layout_b: str = ""
    allow_ungated_activation: bool = True
    last_axis_divisibility: int = 0
    rank_range: tuple[int, int] = (0, 0)

    @classmethod
    def create(
        cls,
        k_min: int = 0,
        k_max_exclusive: int = 0,
        n_max_inclusive: int = 0,
        require_even_n: bool = False,
        require_even_k_for_fp4: bool = False,
        require_even_n_for_fp4_transb: bool = False,
        require_m_divisible_by_ws: bool = False,
        max_comm_bytes_formula: str = 'none',
        hidden_allowed_set: frozenset[int] = frozenset(),
        hidden_range: tuple[int, int] = (0, 0),
        hidden_divisibility: int = 0,
        inter_min: int = 0,
        inter_max: int = 0,
        inter_divisibility: int = 0,
        topk_range: tuple[int, int] = (0, 0),
        max_shared_experts_per_rank: int = -1,
        head_dim_allowed_set: frozenset[int] = frozenset(),
        rope_dim_allowed_set: frozenset[int] = frozenset(),
        kv_heads_allowed_set: frozenset[int] = frozenset(),
        max_experts: int = 0,
        required_layout_b: str = '',
        allow_ungated_activation: bool = True,
        last_axis_divisibility: int = 0,
        rank_range: tuple[int, int] = (0, 0),
    ) -> AbiShapeConstraints:
        for flag_name, flag in (
            ("require_even_n", require_even_n),
            ("require_even_k_for_fp4", require_even_k_for_fp4),
            ("require_even_n_for_fp4_transb", require_even_n_for_fp4_transb),
            ("require_m_divisible_by_ws", require_m_divisible_by_ws),
            ("allow_ungated_activation", allow_ungated_activation),
        ):
            if not isinstance(flag, bool):
                raise ModelingError(f"abi_shape_{flag_name}_invalid")
        k_min = _int_val(k_min, "abi_shape_k_min_invalid", minimum=0)
        k_max = _int_val(k_max_exclusive, "abi_shape_k_max_invalid", minimum=0)
        if k_max > 0 and k_max <= k_min:
            raise ModelingError(f"abi_shape_k_bounds_invalid:{k_min}>={k_max}")
        n_max = _int_val(n_max_inclusive, "abi_shape_n_max_invalid", minimum=0)
        inter_min = _int_val(inter_min, "abi_shape_inter_min_invalid", minimum=0)
        inter_max = _int_val(inter_max, "abi_shape_inter_max_invalid", minimum=0)
        if inter_max > 0 and inter_max < inter_min:
            raise ModelingError(f"abi_shape_inter_bounds_invalid:{inter_min}>{inter_max}")
        hidden_allowed = frozenset(
            _int_val(v, "abi_shape_hidden_allowed_invalid", minimum=1)
            for v in hidden_allowed_set
        )
        head_dim_allowed = frozenset(
            _int_val(v, "abi_shape_head_dim_allowed_invalid", minimum=1)
            for v in head_dim_allowed_set
        )
        rope_dim_allowed = frozenset(
            _int_val(v, "abi_shape_rope_dim_allowed_invalid", minimum=1)
            for v in rope_dim_allowed_set
        )
        kv_heads_allowed = frozenset(
            _int_val(v, "abi_shape_kv_heads_allowed_invalid", minimum=1)
            for v in kv_heads_allowed_set
        )
        hidden_range = _validate_bounds_pair(hidden_range, "abi_shape_hidden_range_invalid")
        topk_range = _validate_bounds_pair(topk_range, "abi_shape_topk_range_invalid")
        rank_range = _validate_bounds_pair(rank_range, "abi_shape_rank_range_invalid")
        if not isinstance(required_layout_b, str) or (
            required_layout_b and required_layout_b not in OPERAND_LAYOUTS
        ):
            raise ModelingError(f"abi_shape_required_layout_b_invalid:{required_layout_b!r}")
        k_max_exclusive = k_max
        n_max_inclusive = n_max
        hidden_divisibility = _int_val(hidden_divisibility, "abi_shape_hidden_div_invalid", minimum=0)
        inter_divisibility = _int_val(inter_divisibility, "abi_shape_inter_div_invalid", minimum=0)
        max_shared_experts_per_rank = _int_val(max_shared_experts_per_rank, "abi_shape_max_shared_invalid", minimum=-1)
        max_experts = _int_val(max_experts, "abi_shape_max_experts_invalid", minimum=0)
        last_axis_divisibility = _int_val(last_axis_divisibility, "abi_shape_last_axis_div_invalid", minimum=0)
        hidden_allowed_set = hidden_allowed
        head_dim_allowed_set = head_dim_allowed
        rope_dim_allowed_set = rope_dim_allowed
        kv_heads_allowed_set = kv_heads_allowed
        max_comm_bytes_formula = _req_str(max_comm_bytes_formula, "abi_shape_comm_formula_required")
        return cls(
            k_min=k_min,
            k_max_exclusive=k_max_exclusive,
            n_max_inclusive=n_max_inclusive,
            require_even_n=require_even_n,
            require_even_k_for_fp4=require_even_k_for_fp4,
            require_even_n_for_fp4_transb=require_even_n_for_fp4_transb,
            require_m_divisible_by_ws=require_m_divisible_by_ws,
            max_comm_bytes_formula=max_comm_bytes_formula,
            hidden_allowed_set=hidden_allowed_set,
            hidden_range=hidden_range,
            hidden_divisibility=hidden_divisibility,
            inter_min=inter_min,
            inter_max=inter_max,
            inter_divisibility=inter_divisibility,
            topk_range=topk_range,
            max_shared_experts_per_rank=max_shared_experts_per_rank,
            head_dim_allowed_set=head_dim_allowed_set,
            rope_dim_allowed_set=rope_dim_allowed_set,
            kv_heads_allowed_set=kv_heads_allowed_set,
            max_experts=max_experts,
            required_layout_b=required_layout_b,
            allow_ungated_activation=allow_ungated_activation,
            last_axis_divisibility=last_axis_divisibility,
            rank_range=rank_range,
        )

    def to_dict(self) -> JsonObject:
        out: JsonObject = {
            "k_min": self.k_min,
            "k_max_exclusive": self.k_max_exclusive,
            "n_max_inclusive": self.n_max_inclusive,
            "require_even_n": self.require_even_n,
            "require_even_k_for_fp4": self.require_even_k_for_fp4,
            "require_even_n_for_fp4_transb": self.require_even_n_for_fp4_transb,
            "require_m_divisible_by_ws": self.require_m_divisible_by_ws,
            "max_comm_bytes_formula": self.max_comm_bytes_formula,
            "hidden_allowed_set": [item for item in sorted(self.hidden_allowed_set)],
            "hidden_range": list(self.hidden_range),
            "hidden_divisibility": self.hidden_divisibility,
            "inter_min": self.inter_min,
            "inter_max": self.inter_max,
            "inter_divisibility": self.inter_divisibility,
            "topk_range": list(self.topk_range),
            "max_shared_experts_per_rank": self.max_shared_experts_per_rank,
        }
        if self.head_dim_allowed_set:
            out["head_dim_allowed_set"] = [item for item in sorted(self.head_dim_allowed_set)]
        if self.rope_dim_allowed_set:
            out["rope_dim_allowed_set"] = [item for item in sorted(self.rope_dim_allowed_set)]
        if self.kv_heads_allowed_set:
            out["kv_heads_allowed_set"] = [item for item in sorted(self.kv_heads_allowed_set)]
        if self.max_experts:
            out["max_experts"] = self.max_experts
        if self.required_layout_b:
            out["required_layout_b"] = self.required_layout_b
        if not self.allow_ungated_activation:
            out["allow_ungated_activation"] = self.allow_ungated_activation
        if self.last_axis_divisibility:
            out["last_axis_divisibility"] = self.last_axis_divisibility
        if self.rank_range != (0, 0):
            out["rank_range"] = list(self.rank_range)
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allow_ungated_activation": encode(self.allow_ungated_activation),
            "head_dim_allowed_set": encode(self.head_dim_allowed_set),
            "hidden_allowed_set": encode(self.hidden_allowed_set),
            "hidden_divisibility": encode(self.hidden_divisibility),
            "hidden_range": encode(self.hidden_range),
            "inter_divisibility": encode(self.inter_divisibility),
            "inter_max": encode(self.inter_max),
            "inter_min": encode(self.inter_min),
            "k_max_exclusive": encode(self.k_max_exclusive),
            "k_min": encode(self.k_min),
            "kv_heads_allowed_set": encode(self.kv_heads_allowed_set),
            "last_axis_divisibility": encode(self.last_axis_divisibility),
            "max_comm_bytes_formula": encode(self.max_comm_bytes_formula),
            "max_experts": encode(self.max_experts),
            "max_shared_experts_per_rank": encode(self.max_shared_experts_per_rank),
            "n_max_inclusive": encode(self.n_max_inclusive),
            "rank_range": encode(self.rank_range),
            "require_even_k_for_fp4": encode(self.require_even_k_for_fp4),
            "require_even_n": encode(self.require_even_n),
            "require_even_n_for_fp4_transb": encode(self.require_even_n_for_fp4_transb),
            "require_m_divisible_by_ws": encode(self.require_m_divisible_by_ws),
            "required_layout_b": encode(self.required_layout_b),
            "rope_dim_allowed_set": encode(self.rope_dim_allowed_set),
            "topk_range": encode(self.topk_range),
        }


@dataclass(frozen=True, slots=True)
class AbiQueryKey:
    """Zero-default composite invocation signature derived strictly from LogicalOpNode / PhysicalKernelOp."""

    soc_arch: SocArch
    sku_id: str
    abi_id: str
    graph_motif: str
    model_scope: ModelScope
    draft_quant_mode: str
    pr_track: StackTrack
    operands: tuple[OperandPortSig, ...]
    outputs: tuple[OperandPortSig, ...]
    rank_placement: RankPlacement
    world_size: int
    comm_group_id: str
    comm_domain_width: int
    comm_dtype: str
    reduction_kind: str
    activation_kind: str
    activation_params: tuple[tuple[str, float], ...]
    has_bias: bool
    has_active_mask: bool
    dispatch_quant_mode: int
    shared_experts_per_rank: int
    top_k: int
    moe_expert_num: int
    qk_rope_head_dim: int
    mla_variant: MlaVariantKind
    sfa_dcp_active: bool
    pcp_size: int
    kv_cache_dtype: str
    has_kpool_indexer: bool
    dcp_size: int
    is_act_and_mul: bool
    enabled_stack_passes: frozenset[str]
    stack_or_cann_version: str

    @classmethod
    def create(
        cls,
        soc_arch: SocArch,
        sku_id: str,
        abi_id: str,
        graph_motif: str,
        model_scope: ModelScope,
        draft_quant_mode: str,
        pr_track: StackTrack,
        operands: tuple[OperandPortSig, ...],
        outputs: tuple[OperandPortSig, ...],
        rank_placement: RankPlacement,
        world_size: int,
        comm_group_id: str,
        comm_domain_width: int,
        comm_dtype: str,
        reduction_kind: str,
        activation_kind: str,
        activation_params: tuple[tuple[str, float], ...],
        has_bias: bool,
        has_active_mask: bool,
        dispatch_quant_mode: int,
        shared_experts_per_rank: int,
        top_k: int,
        moe_expert_num: int,
        qk_rope_head_dim: int,
        mla_variant: MlaVariantKind,
        sfa_dcp_active: bool,
        pcp_size: int,
        kv_cache_dtype: str,
        has_kpool_indexer: bool,
        dcp_size: int,
        is_act_and_mul: bool,
        enabled_stack_passes: frozenset[str],
        stack_or_cann_version: str,
    ) -> AbiQueryKey:
        soc_arch = validate_soc_arch(soc_arch, "abi_query_invalid_soc_arch")
        sku_id = _req_str(sku_id, "abi_query_empty_sku_id").lower()
        abi_id = _req_str(abi_id, "abi_query_empty_abi_id")
        graph_motif = _req_str(graph_motif, "abi_query_empty_motif")
        stack_or_cann_version = _req_str(stack_or_cann_version, "abi_query_version_required")
        if model_scope not in MODEL_SCOPES:
            raise ModelingError(f"abi_query_invalid_model_scope:{model_scope!r}")
        if pr_track not in STACK_TRACKS:
            raise ModelingError(f"abi_query_invalid_pr_track:{pr_track!r}")
        if rank_placement not in RANK_PLACEMENTS:
            raise ModelingError(f"abi_query_invalid_rank_placement:{rank_placement!r}")
        if mla_variant not in MLA_VARIANT_KINDS:
            raise ModelingError(f"abi_query_invalid_mla_variant:{mla_variant!r}")
        ws = _int_val(world_size, "abi_query_invalid_world_size", minimum=1)
        dom_w = _int_val(comm_domain_width, "abi_query_invalid_domain_width", minimum=1)
        if ws == 1 and rank_placement != "local":
            raise ModelingError(f"abi_query_local_placement_mismatch:{rank_placement}")
        if ws > 1 and rank_placement == "local":
            raise ModelingError(f"abi_query_remote_placement_required:world_size={ws}")
        operands = tuple(operands)
        outputs = tuple(outputs)
        if not operands or not all(isinstance(o, OperandPortSig) for o in operands):
            raise ModelingError(f"abi_query_invalid_operands:{abi_id}")
        if not outputs or not all(isinstance(o, OperandPortSig) for o in outputs):
            raise ModelingError(f"abi_query_invalid_outputs:{abi_id}")
        act_params = []
        for k, v in activation_params:
            num = float(v)
            if isinstance(v, bool) or not math.isfinite(num):
                raise ModelingError(f"abi_query_invalid_activation_param:{k}")
            act_params.append((_req_str(k, "abi_query_invalid_activation_param_key"), num))
        world_size = ws
        comm_domain_width = dom_w
        comm_group_id = _req_str(comm_group_id, "abi_query_comm_group_required")
        comm_dtype = _req_str(comm_dtype, "abi_query_comm_dtype_required").lower()
        draft_quant_mode = _req_str(draft_quant_mode, "abi_query_draft_quant_required").lower()
        reduction_kind = _req_str(reduction_kind, "abi_query_reduction_required").lower()
        activation_kind = _req_str(activation_kind, "abi_query_activation_required").lower()
        kv_cache_dtype = _req_str(kv_cache_dtype, "abi_query_kv_dtype_required").lower()
        activation_params = tuple(act_params)
        dispatch_quant_mode = _int_val(dispatch_quant_mode, "abi_query_dispatch_quant_invalid", minimum=-1)
        shared_experts_per_rank = _int_val(shared_experts_per_rank, "abi_query_shared_experts_invalid", minimum=0)
        top_k = _int_val(top_k, "abi_query_topk_invalid", minimum=0)
        moe_expert_num = _int_val(moe_expert_num, "abi_query_experts_invalid", minimum=0)
        qk_rope_head_dim = _int_val(qk_rope_head_dim, "abi_query_rope_dim_invalid", minimum=0)
        pcp_size = _int_val(pcp_size, "abi_query_pcp_invalid", minimum=1)
        dcp_size = _int_val(dcp_size, "abi_query_dcp_invalid", minimum=1)
        enabled_stack_passes = frozenset(str(p) for p in enabled_stack_passes)
        return cls(
            soc_arch=soc_arch,
            sku_id=sku_id,
            abi_id=abi_id,
            graph_motif=graph_motif,
            model_scope=model_scope,
            draft_quant_mode=draft_quant_mode,
            pr_track=pr_track,
            operands=operands,
            outputs=outputs,
            rank_placement=rank_placement,
            world_size=world_size,
            comm_group_id=comm_group_id,
            comm_domain_width=comm_domain_width,
            comm_dtype=comm_dtype,
            reduction_kind=reduction_kind,
            activation_kind=activation_kind,
            activation_params=activation_params,
            has_bias=has_bias,
            has_active_mask=has_active_mask,
            dispatch_quant_mode=dispatch_quant_mode,
            shared_experts_per_rank=shared_experts_per_rank,
            top_k=top_k,
            moe_expert_num=moe_expert_num,
            qk_rope_head_dim=qk_rope_head_dim,
            mla_variant=mla_variant,
            sfa_dcp_active=sfa_dcp_active,
            pcp_size=pcp_size,
            kv_cache_dtype=kv_cache_dtype,
            has_kpool_indexer=has_kpool_indexer,
            dcp_size=dcp_size,
            is_act_and_mul=is_act_and_mul,
            enabled_stack_passes=enabled_stack_passes,
            stack_or_cann_version=stack_or_cann_version,
        )

    def to_dict(self) -> JsonObject:
        return {
            "soc_arch": self.soc_arch,
            "sku_id": self.sku_id,
            "abi_id": self.abi_id,
            "graph_motif": self.graph_motif,
            "model_scope": self.model_scope,
            "draft_quant_mode": self.draft_quant_mode,
            "pr_track": self.pr_track,
            "operands": [o.to_dict() for o in self.operands],
            "outputs": [o.to_dict() for o in self.outputs],
            "rank_placement": self.rank_placement,
            "world_size": self.world_size,
            "comm_group_id": self.comm_group_id,
            "comm_domain_width": self.comm_domain_width,
            "comm_dtype": self.comm_dtype,
            "reduction_kind": self.reduction_kind,
            "activation_kind": self.activation_kind,
            "activation_params": [[k, v] for k, v in self.activation_params],
            "has_bias": self.has_bias,
            "has_active_mask": self.has_active_mask,
            "dispatch_quant_mode": self.dispatch_quant_mode,
            "shared_experts_per_rank": self.shared_experts_per_rank,
            "top_k": self.top_k,
            "moe_expert_num": self.moe_expert_num,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "mla_variant": self.mla_variant,
            "sfa_dcp_active": self.sfa_dcp_active,
            "pcp_size": self.pcp_size,
            "kv_cache_dtype": self.kv_cache_dtype,
            "has_kpool_indexer": self.has_kpool_indexer,
            "dcp_size": self.dcp_size,
            "is_act_and_mul": self.is_act_and_mul,
            "enabled_stack_passes": [item for item in sorted(self.enabled_stack_passes)],
            "stack_or_cann_version": self.stack_or_cann_version,
        }

    def canonical_digest(self) -> str:
        """SHA-256 over every typed invocation field (zero unhashed loophole)."""
        return _sha256_canonical(self.to_dict())


@dataclass(frozen=True, slots=True)
class ProbedAbiEntry:
    """One jointly constrained real-device ABI entry (CANN or non-CANN backend)."""

    entry_id: str
    abi_id: str
    available_on_device: bool
    backend_kind: AbiBackendKind
    symbol_or_kernel: str
    device_arch: SocArch
    stack_or_cann_version: str
    role: str
    dtype_tuple: tuple[tuple[str, ...], ...]
    shape_constraints: AbiShapeConstraints
    source_ref: SourceRef
    graph_motif: str = ""
    upstream_track: ManifestEntryTrack = "merged"
    required_stack_pass_id: str = ""
    required_mechanism_id: str = ""
    upstream_ref: str = ""
    op_plugin_ref: str = ""
    cann_check_params_ref: str = ""
    device_kernel_expansion: tuple[str, ...] = field(default_factory=tuple)
    allowed_output_tuples: tuple[tuple[str, ...], ...] = ()
    allowed_rank_placements: frozenset[RankPlacement] = frozenset({"local"})
    allowed_world_sizes: frozenset[int] = frozenset({1})
    allowed_activations: frozenset[str] = frozenset({"none"})
    allowed_model_scopes: frozenset[ModelScope] = frozenset({"target", "draft"})
    allow_bias: bool = True
    require_no_bias: bool = False
    require_bias: bool = False
    probe_signature_sha256: str = ""
    probe_domain_note: str = ""
    min_cann_version: Slot[CannVersionSpec] = EMPTY_SLOT
    max_cann_version: Slot[CannVersionSpec] = EMPTY_SLOT
    verified_cann_versions: tuple[CannVersionSpec, ...] = ()
    optional_provider_pkg: Slot[str] = EMPTY_SLOT
    tuple_core_types: tuple[TupleCoreType, ...] = ()
    launch_ports: Slot[DeclaredLaunchPortContract] = EMPTY_SLOT
    tuple_launch_ports: tuple[Slot[DeclaredLaunchPortContract], ...] = ()

    @classmethod
    def create(
        cls,
        entry_id: str,
        abi_id: str,
        available_on_device: bool,
        backend_kind: AbiBackendKind,
        symbol_or_kernel: str,
        device_arch: SocArch,
        stack_or_cann_version: str,
        role: str,
        dtype_tuple: tuple[tuple[str, ...], ...],
        shape_constraints: AbiShapeConstraints,
        source_ref: SourceRef,
        graph_motif: str = '',
        upstream_track: ManifestEntryTrack = 'merged',
        required_stack_pass_id: str = '',
        required_mechanism_id: str = '',
        upstream_ref: str = '',
        op_plugin_ref: str = '',
        cann_check_params_ref: str = '',
        device_kernel_expansion: Sequence[str] = (),
        allowed_output_tuples: tuple[tuple[str, ...], ...] = (),
        allowed_rank_placements: frozenset[RankPlacement] = frozenset({'local'}),
        allowed_world_sizes: frozenset[int] = frozenset({1}),
        allowed_activations: frozenset[str] = frozenset({'none'}),
        allowed_model_scopes: frozenset[ModelScope] = frozenset({'target', 'draft'}),
        allow_bias: bool = True,
        require_no_bias: bool = False,
        require_bias: bool = False,
        probe_signature_sha256: str = '',
        probe_domain_note: str = '',
        min_cann_version: Slot[CannVersionSpec] = EMPTY_SLOT,
        max_cann_version: Slot[CannVersionSpec] = EMPTY_SLOT,
        verified_cann_versions: tuple[CannVersionSpec, ...] = (),
        optional_provider_pkg: Slot[str] = EMPTY_SLOT,
        tuple_core_types: Sequence[TupleCoreType] = (),
        launch_ports: Slot[DeclaredLaunchPortContract] = EMPTY_SLOT,
        tuple_launch_ports: Sequence[Slot[DeclaredLaunchPortContract]] = (),
    ) -> ProbedAbiEntry:
        entry_id = _req_str(entry_id, "abi_entry_id_required")
        abi_id = _req_str(abi_id, "abi_entry_abi_id_required")
        if not isinstance(available_on_device, bool):
            raise ModelingError("abi_entry_available_flag_invalid")
        if backend_kind not in ABI_BACKEND_KINDS:
            raise ModelingError(f"abi_entry_backend_invalid:{backend_kind!r}")
        symbol_or_kernel = _req_str(symbol_or_kernel, "abi_entry_symbol_required")
        device_arch = validate_soc_arch(device_arch, "abi_entry_arch_invalid")
        stack_or_cann_version = _req_str(stack_or_cann_version, "abi_entry_version_required")
        role = _req_str(role, "abi_entry_role_required")
        if not isinstance(shape_constraints, AbiShapeConstraints):
            raise ModelingError("abi_entry_shape_constraints_invalid")
        if not isinstance(source_ref, SourceRef):
            raise ModelingError("abi_entry_source_ref_invalid")
        if upstream_track not in MANIFEST_ENTRY_TRACKS:
            raise ModelingError(f"abi_entry_track_invalid:{upstream_track!r}")
        if not (isinstance(allow_bias, bool) and isinstance(require_no_bias, bool) and isinstance(require_bias, bool)):
            raise ModelingError(f"abi_entry_bias_flag_invalid:{entry_id}")
        if allow_bias and require_no_bias:
            raise ModelingError(f"abi_entry_bias_contradiction:{entry_id}")
        if require_bias and (require_no_bias or not allow_bias):
            raise ModelingError(f"abi_entry_bias_contradiction:{entry_id}")
        dtypes = _str_tuples(dtype_tuple, f"abi_entry_dtype_tuple_invalid:{entry_id}")
        if not dtypes:
            raise ModelingError(f"abi_entry_empty_dtype_tuple:{entry_id}")
        outputs = (
            _str_tuples(allowed_output_tuples, f"abi_entry_output_tuple_invalid:{entry_id}")
            if allowed_output_tuples else ()
        )
        placements = frozenset(allowed_rank_placements)
        if not placements or any(p not in RANK_PLACEMENTS for p in placements):
            raise ModelingError(f"abi_entry_rank_placements_invalid:{entry_id}")
        world_sizes = frozenset(
            _int_val(ws, f"abi_entry_world_size_invalid:{entry_id}", minimum=1)
            for ws in allowed_world_sizes
        )
        if not world_sizes:
            raise ModelingError(f"abi_entry_empty_world_sizes:{entry_id}")
        activations = frozenset(_req_str(a, "abi_entry_activation_invalid").lower() for a in allowed_activations)
        if not activations:
            raise ModelingError(f"abi_entry_empty_activations:{entry_id}")
        scopes = frozenset(allowed_model_scopes)
        if not scopes or any(s not in MODEL_SCOPES for s in scopes):
            raise ModelingError(f"abi_entry_model_scopes_invalid:{entry_id}")
        expansion = tuple(_req_str(k, "abi_entry_kernel_expansion_invalid") for k in device_kernel_expansion)
        core_types = tuple(tuple_core_types)
        if core_types and (len(core_types) != len(dtypes) or any(ct not in TUPLE_CORE_TYPES for ct in core_types)):
            raise ModelingError(f"abi_entry_tuple_core_types_invalid:{entry_id}")
        launch_tuple = tuple(tuple_launch_ports)
        if launch_tuple and len(launch_tuple) != len(dtypes):
            raise ModelingError(f"abi_entry_tuple_launch_ports_invalid:{entry_id}")
        dtype_tuple = dtypes
        allowed_output_tuples = outputs
        allowed_rank_placements = placements
        allowed_world_sizes = world_sizes
        allowed_activations = activations
        allowed_model_scopes = scopes
        device_kernel_expansion = expansion
        result = cls(
            entry_id=entry_id,
            abi_id=abi_id,
            available_on_device=available_on_device,
            backend_kind=backend_kind,
            symbol_or_kernel=symbol_or_kernel,
            device_arch=device_arch,
            stack_or_cann_version=stack_or_cann_version,
            role=role,
            dtype_tuple=dtype_tuple,
            shape_constraints=shape_constraints,
            source_ref=source_ref,
            graph_motif=graph_motif,
            upstream_track=upstream_track,
            required_stack_pass_id=required_stack_pass_id,
            required_mechanism_id=required_mechanism_id,
            upstream_ref=upstream_ref,
            op_plugin_ref=op_plugin_ref,
            cann_check_params_ref=cann_check_params_ref,
            device_kernel_expansion=device_kernel_expansion,
            allowed_output_tuples=allowed_output_tuples,
            allowed_rank_placements=allowed_rank_placements,
            allowed_world_sizes=allowed_world_sizes,
            allowed_activations=allowed_activations,
            allowed_model_scopes=allowed_model_scopes,
            allow_bias=allow_bias,
            require_no_bias=require_no_bias,
            require_bias=require_bias,
            probe_signature_sha256=probe_signature_sha256,
            probe_domain_note=probe_domain_note,
            min_cann_version=min_cann_version,
            max_cann_version=max_cann_version,
            verified_cann_versions=verified_cann_versions,
            optional_provider_pkg=optional_provider_pkg,
            tuple_core_types=core_types,
            launch_ports=launch_ports,
            tuple_launch_ports=launch_tuple,
        )
        return result

    def __post_init__(self) -> None:
        self._validate_device_evidence()
        self._validate_cann_window()

    def _validate_cann_window(self) -> None:
        minimum, maximum = self.min_cann_version, self.max_cann_version
        if not minimum.present and (maximum.present or self.verified_cann_versions or self.optional_provider_pkg.present):
            raise ModelingError(f"abi_entry_min_cann_version_required:{self.entry_id}")
        if minimum.present and maximum.present and maximum.value < minimum.value:
            raise ModelingError(f"abi_entry_cann_window_inverted:{self.entry_id}")
        if any(not self.supports_cann_version(version) for version in self.verified_cann_versions):
            raise ModelingError(f"abi_entry_verified_version_outside_window:{self.entry_id}")
        if self.optional_provider_pkg.present and not self.optional_provider_pkg.value.strip():
            raise ModelingError(f"abi_entry_empty_provider:{self.entry_id}")

    def supports_cann_version(self, version: CannVersionSpec) -> bool:
        return self.min_cann_version.present and cann_version_in_window(
            version, self.min_cann_version.value, self.max_cann_version.value if self.max_cann_version.present else None,
        )

    def verification_basis(
        self, version: CannVersionSpec,
    ) -> Slot[Literal["verified_shipping", "range_inferred_shipping"]]:
        if not self.available_on_device or self.upstream_track != "merged" or not self.supports_cann_version(version):
            return EMPTY_SLOT
        if version in self.verified_cann_versions:
            return Slot.of("verified_shipping")
        return Slot.of("range_inferred_shipping")

    def _validate_device_evidence(self) -> None:
        if self.upstream_track == "unmerged_pr" and not self.required_mechanism_id.strip():
            raise ModelingError(f"abi_entry_proposed_missing_mechanism_id:{self.entry_id}")
        if not self.available_on_device:
            if self.source_ref.source_sha256:
                _validate_sha256(self.source_ref.source_sha256, f"abi_entry_source_sha256_invalid:{self.entry_id}")
            if self.probe_signature_sha256:
                _validate_sha256(self.probe_signature_sha256, f"abi_entry_probe_sha256_invalid:{self.entry_id}")
            return
        if self.backend_kind not in HARDWARE_USABLE_ABI_BACKENDS:
            raise ModelingError(
                f"abi_entry_non_device_backend_marked_available:{self.entry_id}:{self.backend_kind}"
            )
        resolve_l1_backend_kind(self.backend_kind, role=self.role, abi_id=self.abi_id, symbol=self.symbol_or_kernel)
        _validate_nonempty_source_ref(self.source_ref, f"abi_entry_source_ref_incomplete:{self.entry_id}")
        _validate_sha256(self.probe_signature_sha256, f"abi_entry_probe_sha256_invalid:{self.entry_id}")
        if not self.device_kernel_expansion:
            raise ModelingError(f"abi_entry_missing_kernel_expansion:{self.entry_id}")
        if self.backend_kind in CANN_PACKAGE_ABI_BACKENDS and not self.cann_check_params_ref.strip():
            raise ModelingError(f"abi_entry_cann_missing_check_params_ref:{self.entry_id}")

    @property
    def is_cann_package(self) -> bool:
        return self.backend_kind in CANN_PACKAGE_ABI_BACKENDS

    @property
    def is_non_cann_package(self) -> bool:
        return self.backend_kind in NON_CANN_ABI_BACKENDS

    def to_dict(self) -> JsonObject:
        out: JsonObject = {
            "entry_id": self.entry_id,
            "abi_id": self.abi_id,
            "available_on_device": self.available_on_device,
            "backend_kind": self.backend_kind,
            "symbol_or_kernel": self.symbol_or_kernel,
            "device_arch": self.device_arch,
            "stack_or_cann_version": self.stack_or_cann_version,
            "role": self.role,
            "dtype_tuple": [list(t) for t in self.dtype_tuple],
            "shape_constraints": self.shape_constraints.to_dict(),
            "source_ref": {**self.source_ref.to_dict()},
            "graph_motif": self.graph_motif,
            "upstream_track": self.upstream_track,
            "required_stack_pass_id": self.required_stack_pass_id,
            "required_mechanism_id": self.required_mechanism_id,
            "upstream_ref": self.upstream_ref,
            "op_plugin_ref": self.op_plugin_ref,
            "cann_check_params_ref": self.cann_check_params_ref,
            "device_kernel_expansion": list(self.device_kernel_expansion),
            "allowed_output_tuples": [list(t) for t in self.allowed_output_tuples],
            "allowed_rank_placements": [item for item in sorted(self.allowed_rank_placements)],
            "allowed_world_sizes": [item for item in sorted(self.allowed_world_sizes)],
            "allowed_activations": [item for item in sorted(self.allowed_activations)],
            "allowed_model_scopes": [item for item in sorted(self.allowed_model_scopes)],
            "allow_bias": self.allow_bias,
            "require_no_bias": self.require_no_bias,
            "probe_signature_sha256": self.probe_signature_sha256,
            "probe_domain_note": self.probe_domain_note,
        }
        if self.require_bias:
            out["require_bias"] = self.require_bias
        if self.tuple_core_types:
            out["tuple_core_types"] = list(self.tuple_core_types)
        if self.launch_ports.present:
            out["launch_ports"] = self.launch_ports.value.to_dict()
        if self.tuple_launch_ports:
            out["tuple_launch_ports"] = [item.value.to_dict() if item.present else JsonNull.NULL for item in self.tuple_launch_ports]
        if self.min_cann_version.present:
            out.update(
                min_cann_version=self.min_cann_version.value.raw_version,
                max_cann_version=self.max_cann_version.value.raw_version if self.max_cann_version.present else JsonNull.NULL,
                verified_cann_versions=[version.raw_version for version in self.verified_cann_versions],
                optional_provider_pkg=slot_wire_value(self.optional_provider_pkg),
            )
        return encode_abi_wire(out)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_id": encode(self.abi_id),
            "allow_bias": encode(self.allow_bias),
            "allowed_activations": encode(self.allowed_activations),
            "allowed_model_scopes": encode(self.allowed_model_scopes),
            "allowed_output_tuples": encode(self.allowed_output_tuples),
            "allowed_rank_placements": encode(self.allowed_rank_placements),
            "allowed_world_sizes": encode(self.allowed_world_sizes),
            "available_on_device": encode(self.available_on_device),
            "backend_kind": encode(self.backend_kind),
            "cann_check_params_ref": encode(self.cann_check_params_ref),
            "device_arch": encode(self.device_arch),
            "device_kernel_expansion": encode(self.device_kernel_expansion),
            "dtype_tuple": encode(self.dtype_tuple),
            "entry_id": encode(self.entry_id),
            "graph_motif": encode(self.graph_motif),
            "max_cann_version": encode(Slot.value_or(self.max_cann_version, JsonNull.NULL)),
            "min_cann_version": encode(Slot.value_or(self.min_cann_version, JsonNull.NULL)),
            "op_plugin_ref": encode(self.op_plugin_ref),
            "optional_provider_pkg": encode(Slot.value_or(self.optional_provider_pkg, JsonNull.NULL)),
            "probe_domain_note": encode(self.probe_domain_note),
            "probe_signature_sha256": encode(self.probe_signature_sha256),
            "require_bias": encode(self.require_bias),
            "require_no_bias": encode(self.require_no_bias),
            "required_mechanism_id": encode(self.required_mechanism_id),
            "required_stack_pass_id": encode(self.required_stack_pass_id),
            "role": encode(self.role),
            "shape_constraints": encode(self.shape_constraints),
            "source_ref": encode(self.source_ref),
            "stack_or_cann_version": encode(self.stack_or_cann_version),
            "symbol_or_kernel": encode(self.symbol_or_kernel),
            "tuple_core_types": encode(self.tuple_core_types),
            "launch_ports": encode(self.launch_ports),
            "tuple_launch_ports": encode(self.tuple_launch_ports),
            "upstream_ref": encode(self.upstream_ref),
            "upstream_track": encode(self.upstream_track),
            "verified_cann_versions": encode(self.verified_cann_versions),
        }


@dataclass(frozen=True, slots=True)
class AbiSupportVerdict:
    """Authoritative ABI admissibility verdict for CANN and non-CANN hardware ops."""

    abi_id: str
    status: AbiVerdictStatus
    available_on_device: bool
    backend_kind: AbiBackendKind
    device_arch: SocArch
    stack_or_cann_version: str
    act_dtype: str
    weight_dtype: str
    quant_mode: str
    probe_manifest_sha256: str
    engine_speedup_verified: bool
    query_digest: str
    matched_entry_id: str = ""
    symbol_or_kernel: str = ""
    matched_lowering_id: str = ""
    matched_lowering_sha256: str = ""
    pr_track: StackTrack = "shipping"
    proposed_pr_ref: str = ""
    rejection_reason: str = ""
    source_ref: Slot[SourceRef] = EMPTY_SLOT
    upstream_ref: str = ""
    op_plugin_ref: str = ""
    cann_check_params_ref: str = ""
    device_kernel_expansion: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def create(
        cls,
        abi_id: str,
        status: AbiVerdictStatus,
        available_on_device: bool,
        backend_kind: AbiBackendKind,
        device_arch: SocArch,
        stack_or_cann_version: str,
        act_dtype: str,
        weight_dtype: str,
        quant_mode: str,
        probe_manifest_sha256: str,
        engine_speedup_verified: bool,
        query_digest: str,
        matched_entry_id: str = '',
        symbol_or_kernel: str = '',
        matched_lowering_id: str = '',
        matched_lowering_sha256: str = '',
        pr_track: StackTrack = 'shipping',
        proposed_pr_ref: str = '',
        rejection_reason: str = '',
        source_ref: Slot[SourceRef] = EMPTY_SLOT,
        upstream_ref: str = '',
        op_plugin_ref: str = '',
        cann_check_params_ref: str = '',
        device_kernel_expansion: Sequence[str] = (),
    ) -> AbiSupportVerdict:
        abi_id = _req_str(abi_id, "abi_verdict_abi_id_required")
        if status not in ABI_VERDICT_STATUSES:
            raise ModelingError(f"abi_verdict_status_invalid:{status!r}")
        if not isinstance(available_on_device, bool):
            raise ModelingError("abi_verdict_available_flag_invalid")
        if backend_kind not in ABI_BACKEND_KINDS:
            raise ModelingError(f"abi_verdict_backend_invalid:{backend_kind!r}")
        device_arch = validate_soc_arch(device_arch, "abi_verdict_arch_invalid")
        if pr_track not in STACK_TRACKS:
            raise ModelingError(f"abi_verdict_track_invalid:{pr_track!r}")
        if not isinstance(engine_speedup_verified, bool):
            raise ModelingError("abi_verdict_speedup_flag_invalid")
        query_digest = _validate_sha256(query_digest, "abi_verdict_query_digest_invalid")
        if matched_lowering_sha256:
            _validate_sha256(matched_lowering_sha256, "abi_verdict_lowering_sha256_invalid")
        stack_or_cann_version = _req_str(stack_or_cann_version, "abi_verdict_version_required")
        if source_ref.present and not isinstance(source_ref.value, SourceRef):
            raise ModelingError("abi_verdict_source_ref_invalid")
        expansion = tuple(_req_str(k, "abi_verdict_kernel_expansion_invalid") for k in device_kernel_expansion)
        device_kernel_expansion = expansion
        result = cls(
            abi_id=abi_id,
            status=status,
            available_on_device=available_on_device,
            backend_kind=backend_kind,
            device_arch=device_arch,
            stack_or_cann_version=stack_or_cann_version,
            act_dtype=act_dtype,
            weight_dtype=weight_dtype,
            quant_mode=quant_mode,
            probe_manifest_sha256=probe_manifest_sha256,
            engine_speedup_verified=engine_speedup_verified,
            query_digest=query_digest,
            matched_entry_id=matched_entry_id,
            symbol_or_kernel=symbol_or_kernel,
            matched_lowering_id=matched_lowering_id,
            matched_lowering_sha256=matched_lowering_sha256,
            pr_track=pr_track,
            proposed_pr_ref=proposed_pr_ref,
            rejection_reason=rejection_reason,
            source_ref=source_ref,
            upstream_ref=upstream_ref,
            op_plugin_ref=op_plugin_ref,
            cann_check_params_ref=cann_check_params_ref,
            device_kernel_expansion=device_kernel_expansion,
        )
        return result

    def __post_init__(self) -> None:
        admitted = self.status in {"admitted_shipping", "admitted_proposed_pr"}
        if self.probe_manifest_sha256 or admitted:
            _validate_sha256(self.probe_manifest_sha256, f"abi_verdict_probe_manifest_sha256_invalid:{self.abi_id}")
        if not admitted and self.source_ref.present and self.source_ref.value.source_sha256:
            _validate_sha256(self.source_ref.value.source_sha256, f"abi_verdict_source_sha256_invalid:{self.abi_id}")
        if admitted:
            if not self.available_on_device:
                raise ModelingError(f"abi_verdict_admitted_requires_available_on_device:{self.abi_id}")
            if self.backend_kind not in HARDWARE_USABLE_ABI_BACKENDS:
                raise ModelingError(f"abi_verdict_admitted_requires_hardware_backend:{self.backend_kind}")
            if not (self.matched_entry_id.strip() and self.symbol_or_kernel.strip() and self.device_kernel_expansion):
                raise ModelingError(f"abi_verdict_incomplete_admission_evidence:{self.abi_id}:{self.status}")
            if not (self.act_dtype.strip() and self.weight_dtype.strip() and self.quant_mode.strip()):
                raise ModelingError(f"abi_verdict_admitted_missing_dtype_evidence:{self.abi_id}")
            if not self.source_ref.present:
                raise ModelingError(f"abi_verdict_admitted_missing_source_ref:{self.abi_id}")
            _validate_nonempty_source_ref(self.source_ref.value, f"abi_verdict_source_ref_incomplete:{self.abi_id}")
            if self.backend_kind in CANN_PACKAGE_ABI_BACKENDS and not self.cann_check_params_ref.strip():
                raise ModelingError(f"abi_verdict_cann_missing_check_params_ref:{self.abi_id}")
        if self.status == "admitted_shipping" and self.pr_track == "eager":
            raise ModelingError(f"abi_verdict_eager_cannot_admit_shipping:{self.abi_id}")
        if self.status == "admitted_proposed_pr":
            if self.pr_track not in {"proposed", "target"}:
                raise ModelingError(f"abi_verdict_proposed_disallowed_on_track:{self.pr_track}")
            if not self.proposed_pr_ref.strip():
                raise ModelingError(f"abi_verdict_proposed_missing_pr_ref:{self.abi_id}")
        if self.status == "rejected_abi" and not self.rejection_reason.strip():
            raise ModelingError(f"abi_verdict_rejected_missing_reason:{self.abi_id}")
        if self.status == "custom_synthesis" and self.pr_track != "target":
            raise ModelingError(f"abi_verdict_custom_synthesis_requires_target_track:{self.pr_track}")

    def to_dict(self) -> JsonObject:
        payload: JsonObject = {
            "abi_id": self.abi_id,
            "status": self.status,
            "available_on_device": self.available_on_device,
            "backend_kind": self.backend_kind,
            "device_arch": self.device_arch,
            "stack_or_cann_version": self.stack_or_cann_version,
            "act_dtype": self.act_dtype,
            "weight_dtype": self.weight_dtype,
            "quant_mode": self.quant_mode,
            "probe_manifest_sha256": self.probe_manifest_sha256,
            "engine_speedup_verified": self.engine_speedup_verified,
            "query_digest": self.query_digest,
            "matched_entry_id": self.matched_entry_id,
            "symbol_or_kernel": self.symbol_or_kernel,
            "matched_lowering_id": self.matched_lowering_id,
            "matched_lowering_sha256": self.matched_lowering_sha256,
            "pr_track": self.pr_track,
            "proposed_pr_ref": self.proposed_pr_ref,
            "rejection_reason": self.rejection_reason,
            "source_ref": {**self.source_ref.value.to_dict()} if self.source_ref.present else JsonNull.NULL,
            "upstream_ref": self.upstream_ref,
            "op_plugin_ref": self.op_plugin_ref,
            "cann_check_params_ref": self.cann_check_params_ref,
            "device_kernel_expansion": list(self.device_kernel_expansion),
        }
        return encode_abi_wire(payload)


_ABI_WIRE_DECODE_KEYS = {"vllm_ascend_track": "upstream_track", "vllm_ascend_ref": "upstream_ref"}
_ABI_WIRE_ENCODE_KEYS = {"upstream_track": "vllm_ascend_track", "upstream_ref": "vllm_ascend_ref"}
_ABI_WIRE_DECODE_BACKENDS = {"vllm_ascend_csrc": "ascend_custom_ops"}
_ABI_WIRE_ENCODE_BACKENDS = {"ascend_custom_ops": "vllm_ascend_csrc"}


def decode_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject:
    """Normalize sealed ABI catalog entries into neutral simulator field names."""
    wire: JsonObject = {
        (_ABI_WIRE_DECODE_KEYS.get(key) or key): value
        for key, value in payload.items()
    }
    if isinstance(backend := wire.get("backend_kind"), str) and backend in _ABI_WIRE_DECODE_BACKENDS:
        wire["backend_kind"] = _ABI_WIRE_DECODE_BACKENDS[backend]
    return wire


def encode_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject:
    """Preserve sealed ABI catalog wire names covered by payload SHA-256 digests."""
    wire: JsonObject = {
        (_ABI_WIRE_ENCODE_KEYS.get(key) or key): value
        for key, value in payload.items()
    }
    if isinstance(backend := wire.get("backend_kind"), str) and backend in _ABI_WIRE_ENCODE_BACKENDS:
        wire["backend_kind"] = _ABI_WIRE_ENCODE_BACKENDS[backend]
    return wire


def _entry_id(entry: ProbedAbiEntry) -> str:
    return entry.entry_id


@dataclass(frozen=True, slots=True)
class AbiCatalogSnapshot:
    """SHA-256 sealed per-SoC catalog of CANN and non-CANN hardware-usable ABIs."""

    device_arch: SocArch
    sku_id: str
    stack_or_cann_version: str
    entries: tuple[ProbedAbiEntry, ...]
    schema_version: str = ABI_CATALOG_SCHEMA
    payload_sha256: str = ""

    def __post_init__(self) -> None:
        if self.payload_sha256 != "":
            _validate_sha256(self.payload_sha256, "abi_catalog_sha256_invalid")

    @classmethod
    def create(
        cls,
        device_arch: SocArch,
        sku_id: str,
        stack_or_cann_version: str,
        entries: tuple[ProbedAbiEntry, ...],
        schema_version: str = ABI_CATALOG_SCHEMA,
        payload_sha256: str = '',
    ) -> AbiCatalogSnapshot:
        device_arch = validate_soc_arch(device_arch, "abi_catalog_arch_invalid")
        sku_id = _req_str(sku_id, "abi_catalog_sku_required").lower()
        stack_or_cann_version = _req_str(stack_or_cann_version, "abi_catalog_version_required")
        if schema_version not in {ABI_CATALOG_SCHEMA, ABI_MATRIX_SCHEMA}:
            raise ModelingError(f"abi_catalog_schema_invalid:{schema_version!r}")
        entries = tuple(entries)
        if not entries or not all(isinstance(e, ProbedAbiEntry) for e in entries):
            raise ModelingError("abi_catalog_entries_invalid")
        seen_ids: set[str] = set()
        for entry in entries:
            if (entry.min_cann_version.present) != (schema_version == ABI_MATRIX_SCHEMA):
                raise ModelingError(f"abi_catalog_entry_schema_mismatch:{entry.entry_id}:{schema_version}")
            if entry.device_arch != device_arch:
                raise ModelingError(
                    f"abi_catalog_arch_mismatch:{entry.entry_id}:{entry.device_arch}!={device_arch}"
                )
            if entry.entry_id in seen_ids:
                raise ModelingError(f"abi_catalog_duplicate_entry_id:{entry.entry_id}")
            seen_ids.add(entry.entry_id)
        result = cls(
            device_arch=device_arch,
            sku_id=sku_id,
            stack_or_cann_version=stack_or_cann_version,
            entries=entries,
            schema_version=schema_version,
            payload_sha256=payload_sha256,
        )
        computed = result._compute_payload_sha256()
        if not payload_sha256:
            return replace(result, payload_sha256=computed)
        if payload_sha256 != computed:
            raise ModelingError(
                f"abi_catalog_sha256_mismatch:declared={payload_sha256}:computed={computed}"
            )
        return result

    def _compute_payload_sha256(self) -> str:
        canonical: JsonObject = {
            "schema_version": self.schema_version,
            "device_arch": self.device_arch,
            "sku_id": self.sku_id,
            "stack_or_cann_version": self.stack_or_cann_version,
            "entries": [e.to_dict() for e in sorted(self.entries, key=_entry_id)],
        }
        return _sha256_canonical(canonical)

    def entries_for(self, abi_id: str) -> tuple[ProbedAbiEntry, ...]:
        return tuple(e for e in self.entries if e.abi_id == abi_id)

    def entries_by_backend(self, backend_kind: AbiBackendKind) -> tuple[ProbedAbiEntry, ...]:
        return tuple(e for e in self.entries if e.backend_kind == backend_kind)

    def available_entries(self) -> tuple[ProbedAbiEntry, ...]:
        return tuple(e for e in self.entries if e.available_on_device)

    def verify_seal(self, expected_sha256: str) -> None:
        _validate_sha256(expected_sha256, "abi_catalog_expected_sha256_invalid")
        if self.payload_sha256 != expected_sha256:
            raise ModelingError(
                f"abi_catalog_seal_mismatch:actual={self.payload_sha256}:expected={expected_sha256}"
            )

    def to_dict(self) -> JsonObject:
        return {
            "schema_version": self.schema_version,
            "device_arch": self.device_arch,
            "sku_id": self.sku_id,
            "stack_or_cann_version": self.stack_or_cann_version,
            "payload_sha256": self.payload_sha256,
            "entries": [e.to_dict() for e in self.entries],
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "device_arch": encode(self.device_arch),
            "entries": encode(self.entries),
            "payload_sha256": encode(self.payload_sha256),
            "schema_version": encode(self.schema_version),
            "sku_id": encode(self.sku_id),
            "stack_or_cann_version": encode(self.stack_or_cann_version),
        }


def validate_fusion_tier_verdict(fusion_tier: FusionTier, verdict: AbiSupportVerdict) -> None:
    """Enforce bidirectional Equation 7 between ``fusion_tier`` and ``AbiSupportVerdict``."""
    if fusion_tier not in FUSION_TIERS:
        raise ModelingError(f"fusion_tier_invalid:{fusion_tier!r}")
    if not isinstance(verdict, AbiSupportVerdict):
        raise ModelingError("fusion_tier_verdict_type_invalid")
    is_verified_shipping = (
        verdict.status == "admitted_shipping"
        and verdict.available_on_device
        and bool(verdict.probe_manifest_sha256)
        and verdict.engine_speedup_verified
    )
    is_verified_proposed = (
        verdict.status == "admitted_proposed_pr"
        and verdict.available_on_device
        and bool(verdict.probe_manifest_sha256)
        and verdict.engine_speedup_verified
    )
    if fusion_tier == "K1_shipping" and not is_verified_shipping:
        raise ModelingError(f"fuse_region_unverified_shipping_claim:{verdict.abi_id}")
    if is_verified_shipping and fusion_tier != "K1_shipping":
        raise ModelingError(f"fuse_region_shipping_tier_downgrade_forbidden:{verdict.abi_id}:{fusion_tier}")
    if fusion_tier == "K1_proposed_pr" and not is_verified_proposed:
        raise ModelingError(f"fuse_region_unverified_proposed_claim:{verdict.abi_id}")
    if is_verified_proposed and fusion_tier != "K1_proposed_pr":
        raise ModelingError(f"fuse_region_proposed_tier_downgrade_forbidden:{verdict.abi_id}:{fusion_tier}")
    if fusion_tier in {"K2_epilogue", "K3_dsl_pipeline"} and verdict.pr_track != "target":
        raise ModelingError(f"fuse_region_custom_tier_requires_target_track:{fusion_tier}:{verdict.pr_track}")


ShippingAbiVariant = ProbedAbiEntry
ShippingAbiVerdict = AbiSupportVerdict

__all__ = [
    "ABI_BACKEND_KINDS",
    "ABI_CATALOG_SCHEMA",
    "ABI_MATRIX_SCHEMA",
    "ABI_VERDICT_STATUSES",
    "CANN_PACKAGE_ABI_BACKENDS",
    "FUSION_TIERS",
    "HARDWARE_USABLE_ABI_BACKENDS",
    "L1_BACKEND_KINDS",
    "MANIFEST_ENTRY_TRACKS",
    "MLA_VARIANT_KINDS",
    "MODEL_SCOPES",
    "NON_CANN_ABI_BACKENDS",
    "OPEN_SYNTHESIS_ABI_BACKENDS",
    "OPERAND_LAYOUTS",
    "RANK_PLACEMENTS",
    "REGION_BACKEND_TARGETS",
    "SOC_ARCHS",
    "AbiBackendKind",
    "AbiCatalogSnapshot",
    "AbiQueryKey",
    "AbiShapeConstraints",
    "AbiSupportVerdict",
    "AbiVerdictStatus",
    "FusionTier",
    "L1BackendKind",
    "ManifestEntryTrack",
    "MlaVariantKind",
    "ModelScope",
    "OperandLayout",
    "OperandPortSig",
    "ProbedAbiEntry",
    "RankPlacement",
    "RegionBackendTarget",
    "ShippingAbiVariant",
    "ShippingAbiVerdict",
    "SocArch",
    "resolve_l1_backend_kind",
    "validate_soc_arch",
    "validate_fusion_tier_verdict",
]
