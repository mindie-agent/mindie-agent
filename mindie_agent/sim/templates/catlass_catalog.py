# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-pinned CATLASS matrix specializations and schedule enumeration.

[Role] Build concrete K2 kernel specs and expose their integer schedule rules.
[Invariants] Enumerate the declared search space before ranking any candidates.
[Timeouts & Locks] Local finite enumeration only. No shared mutable state.
[Side-Effect Policy] Read-only CPU modeling.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from math import prod
from types import MappingProxyType
from typing import TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, LookupResult, Slot
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.tile_solver import (
    DEFAULT_INST_BLOCK_DIM,
    LiveBufferSpec,
    TileCandidate,
    TileShape,
    TileSolution,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.scenario import ResolvedLayerGeometry

from .contracts import (
    DIRECT_MATRIX_ARCH_IDS,
    LEGACY_MATRIX_ARCH_IDS,
    CatlassEpilogue,
    CatlassKernelSpec,
    CatlassScheduler,
    CatlassSwizzle,
    EvgVisitorNode,
    TemplateSourceRef,
    ceil_div,
    evg_order,
    full_load_a_eligible,
)
from .tile_geometry import solve_template_tile

_LOGGER = logging.getLogger(__name__)

_NOMINAL_BUFFER_ALIGNMENT = 32
SIMT_WARP_SIZE = 32
A8W4_PROLOGUE_UB_SLOT_BYTES = 2 * 32 * 1024
GATHER_SCATTER_FULL_LOAD_UB_BYTES = 216 * 1024
_SUBBLOCK_SPLIT = 2
_SWIGLU_SUB_BANKS = 2
_SWIGLU_AUX_SCALE_BUFFERS = 2
_FINALIZE_ONE_DATA_BLOCK_BYTES = 32

CATLASS_REPOSITORY = "Ascend/catlass"
CATLASS_REVISION = "dd03bc0998cbcd67c982e7ab13df6ee15780c6f3"
CATLASS_SOURCE_REFS = (
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/arch/arch.hpp",
        "ae634315dbedfa1f0b66c808caf2763573b801dd0ddba52f2611e1e5a237bca8", "Ascend950", (18, 37)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/arch/cross_core_sync.hpp",
        "5f138acb621c50a28b7aaac748e49148f5ccecc0f3bfed966ed57f40c940db49", "CrossCoreFlagWithReverse", (23, 120)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/catlass.hpp",
        "b19458b6430c303df94c1d2f8c945b3f3b20ff0edb168c945ab0777082cff144", "SIMT_WARP_SIZE", (27, 52)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/dispatch_policy.hpp",
        "0f9c9795b5384f6f211acfaaec9caae62cca99cab3f9c89a8799b337036a38d4", "MmadAtlasA2Pingpong", (38, 42)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_mmad_pingpong.hpp",
        "d006d6ac2067824f3f285b842290e25cc74799e75488a37160468d822bcb5758", "DispatchStagesGetter", (47, 130)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/basic_matmul.hpp",
        "180cd954899fc379740e6a5bff77bac25227b02cd3fe4b82fa9f6b52f2f583b3", "BasicMatmul", (20, 120)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_mmad_pingpong_mutex_tla.hpp",
        "4db59ffb7839192721241b767ee9dd0ef2e3dab51fe22a9e80d46c82f99c5d37", "TOTAL_MUTEX_IDS", (100, 145)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_mmad_pingpong_mutex_tla.hpp",
        "4db59ffb7839192721241b767ee9dd0ef2e3dab51fe22a9e80d46c82f99c5d37", "ENABLE_L1_RESIDENT", (280, 295)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_swizzle.hpp",
        "04ac166dd7f3bf0e57f8eb3dce97c26df88d91e4d169850e899b0502dacf3a14", "GemmIdentityBlockSwizzle", (25, 130)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_swizzle.hpp",
        "04ac166dd7f3bf0e57f8eb3dce97c26df88d91e4d169850e899b0502dacf3a14", "SplitkGemmIdentityBlockSwizzle", (196, 240)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_swizzle.hpp",
        "04ac166dd7f3bf0e57f8eb3dce97c26df88d91e4d169850e899b0502dacf3a14", "StreamkGemmIdentityBlockSwizzle", (870, 1025)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/dynamic_padding_streamk_matmul.hpp",
        "27b07884d4c3f19a5c37d7996bb62dc7c195ef525e97410adc6e5ab5197d4122", "DynamicPaddingStreamkMatmul", (170, 470)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/streamk_matmul_tla.hpp",
        "bf6baaae8bdf969a6c21519da997d9c505d98add5ae187b70e0dc9a65e5a32f4", "StreamkMatmulTla", (25, 120)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/dynamic_padding_multi_core_splitk_matmul.hpp",
        "168ec2485cc2dc29e0d41db053d052e7c1b1505a2b8288bf1ed5152b97a74ed3", "DynamicPaddingMultiCoreSplitkMatmul", (25, 160)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/epilogue/block/block_epilogue_visitor.hpp",
        "4a2ca2b0a0e3b5ca7985a0be23d13dc19f2edc0d745d2df02e491729c169c279", "GetMmadUbTensor", (26, 130)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/epilogue/fusion/operations.hpp",
        "072617fe53081d8f98ac2b3ce7c5b38c52c1125bc01d7203e10effa877723a3d", "Exp", (20, 151)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "examples/64_ascend950_matmul_evg/matmul_evg_add_ub.cpp",
        "975d11bb5ed4b38a978588e1d23edb56f784b573da84085eb1568f0af85bdfac", "EpilogueVisitor", (120, 160)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/grouped_matmul_slice_m.hpp",
        "1506d5d49e4169ea98b19ca434cca03ebd6d14d252d66e4a046e6fc56aabce56", "GroupedMatmulSliceM", (24, 195)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/grouped_mx_matmul_slice_m_swiglu_mx_quant_tla.hpp",
        "18b901ed463bc01b4004af90f743adc1094ab578c399586c6aa54ddce42a8a77", "GroupedMxMatmulSliceMSwigluMxQuantTla", (28, 95)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_mmad_mx_tla.hpp",
        "a946988a9f3a049e8702d01e1c8453c047cf6ab9f4f2fbe7ead94a490dfa974a", "L1_SCALE_FACTOR_K", (30, 120)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/block/block_mmad_mx_a8w4.hpp",
        "f3b30b3de704bbe780bfd2fcb786f59b827345576b53cc64d6917c01e5fb45bb", "BlockMmadA8W4Mx", (29, 110)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "examples/59_ascend950_a8w4_mx_matmul/a8w4_mx.cpp",
        "6c04e637cf8cb8d6b77c7a609ebed44816aec39db6171706d4bc4c2f9900396a", "ElementPrologueB", (50, 200)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "python/tla_dsl/catlass/core_api.py",
        "16a7bbdeb90ed3cd3e62dbcf80172decef0c88cd788a0f672cd7791bb242b324", "thread_block_dim", (8064, 8128)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/matmul_gather_scatter_simt.hpp",
        "c95d5a3d1e7591d3289e42ea26c850b5b0081a9d687eea89cbdda542ef8c5040", "RunMatmulGatherScatterSimt", (80, 140)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/matmul_gather_scatter_full_load.hpp",
        "0495ecca9fd3be283b4e9abcc625daaafbfb8ff647b936d54a8cd6e134d23d3d", "MatmulGatherScatterFullLoadKernelBase", (81, 138)),
    TemplateSourceRef(CATLASS_REPOSITORY, CATLASS_REVISION, "include/catlass/gemm/kernel/grouped_mx_matmul_finalize_routing_tla.hpp",
        "14541031fe54e63ce441777442a70024b9b53dba357ca0d551966e4a99f69757", "GetWorkspaceSize", (150, 165)),
)
_CATLASS_SYMBOLS = MappingProxyType({
    "catlass.basic_pingpong": ("MmadAtlasA2Pingpong", "DispatchStagesGetter", "BasicMatmul"),
    "catlass.mutex_block_mmad": ("TOTAL_MUTEX_IDS", "ENABLE_L1_RESIDENT"),
    "catlass.streamk": ("StreamkGemmIdentityBlockSwizzle", "DynamicPaddingStreamkMatmul", "StreamkMatmulTla", "CrossCoreFlagWithReverse"),
    "catlass.multi_core_splitk": ("SplitkGemmIdentityBlockSwizzle", "DynamicPaddingMultiCoreSplitkMatmul", "CrossCoreFlagWithReverse"),
    "catlass.swizzle": ("GemmIdentityBlockSwizzle", "BasicMatmul"),
    "catlass.evg": ("GetMmadUbTensor", "Exp", "EpilogueVisitor"),
    "catlass.grouped_slice_m": ("GroupedMatmulSliceM",),
    "catlass.grouped_mx_swiglu_mx_quant": ("GroupedMatmulSliceM", "GroupedMxMatmulSliceMSwigluMxQuantTla", "L1_SCALE_FACTOR_K"),
    "catlass.mx_matmul": ("L1_SCALE_FACTOR_K", "BlockMmadA8W4Mx", "ElementPrologueB"),
    "catlass.a5_simt": ("SIMT_WARP_SIZE", "thread_block_dim", "RunMatmulGatherScatterSimt", "GetWorkspaceSize"),
    "catlass.full_load_a_gather_scatter": ("MatmulGatherScatterFullLoadKernelBase",),
})
CATLASS_TEMPLATE_IDS = tuple(_CATLASS_SYMBOLS)
MAX_MUTEX_IDS = 28
MX_SCALE_GROUP = 32
MX_BASEK_FACTOR = 64
A8W4_L1_SCALE_FACTOR_K = 16
A8W4_PROLOGUE_B = "DecompressFp4ToFp8"
A8W4_EXPANDED_B_DTYPE = "fp8_e4m3"
A8W4_PROLOGUE_SLOT_BYTES = 32 * 1024
MX_SCALE_LAYOUT = "E8M0_NZ_G32"
SWIGLU_N_ALIGNMENT = 128
SWIGLU_MAX_GROUPS = 1024
FINALIZE_ROUTING_POLICY = "GroupedMxMatmulFinalizeRoutingTla"
SIMT_TLA_MAX_THREADS = 2048
SIMT_CATLASS_MAX_THREADS = 1024
GATHER_SCATTER_SIMT_UB_BYTES = 64 * 1024
GATHER_SCATTER_FULL_LOAD_A = "MatmulGatherScatterFullLoadA"
GATHER_SCATTER_POLICIES = frozenset({"MatmulGatherScatterSimt", GATHER_SCATTER_FULL_LOAD_A})
GATHER_SCATTER_AIV_MAX_K = 768
STREAMK_TLA_MIN_WORKSPACE = 2 * 1024 * 1024
STREAMK_PARTIAL_SLOTS_PER_CORE = 2
DEFAULT_L1_TILES = ((128, 128, 128), (64, 128, 128), (64, 64, 64))
DEFAULT_L0_PANEL_K = 64
DEFAULT_SWIZZLE_OFFSETS = (1, 2, 3, 4, 6, 8, 12, 16)
DEFAULT_SIMT_BLOCK = (128, 1, 1)
_MATRIX_SHAPE_RANK = 3
_RING_COUNT = 5
_SUBBLOCK_COUNT = 2
_NZ_FRACTAL_N = 16
_MX_EVENT_LIMIT = 8
_DEFAULT_STAGE_DEPTHS = (2, 2, 2, 2, 1)
_MUTEX_STAGE_DEPTHS = (2, 2, 2, 2, 2)
_DTYPE_ALIASES = MappingProxyType({
    "float32": "fp32",
    "float16": "fp16",
    "bfloat16": "bf16",
    "float8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
    "fp4": "fp4_e2m1",
    "hif8": "hifloat8",
    "mx_fp8": "mxfp8",
    "mxfp8_e4m3": "mxfp8",
    "mx_fp4": "mxfp4",
    "mxfp4_e2m1": "mxfp4",
})
_MX_FP8_DTYPES = frozenset({"mxfp8", "fp8_e4m3", "fp8_e5m2"})
_MX_FP4_DTYPES = frozenset({"mxfp4", "fp4_e2m1"})
_MX_MODES = frozenset({"mxfp8", "mxfp4", "a8w4_mx"})
_ALLOWED_OUTPUT_BY_ACC = MappingProxyType({
    "fp32": frozenset({"fp32", "fp16", "bf16"}),
    "int32": frozenset({"int32"}),
})
_LEGACY_OPERAND_ACC = MappingProxyType({
    ("fp16", "fp16"): "fp32",
    ("bf16", "bf16"): "fp32",
    ("fp32", "fp32"): "fp32",
    ("int8", "int8"): "int32",
    ("int4", "int4"): "int32",
})
_DIRECT_ONLY_OPERAND_ACC = MappingProxyType({
    ("fp8_e4m3", "fp8_e4m3"): "fp32",
    ("fp8_e5m2", "fp8_e5m2"): "fp32",
    ("fp8_e4m3", "fp8_e5m2"): "fp32",
    ("fp8_e5m2", "fp8_e4m3"): "fp32",
    ("fp4_e2m1", "fp4_e2m1"): "fp32",
    ("hifloat8", "hifloat8"): "fp32",
})
_NO_BIAS_TEMPLATES = frozenset({
    "catlass.multi_core_splitk",
    "catlass.grouped_mx_swiglu_mx_quant",
    "catlass.grouped_slice_m",
    "catlass.full_load_a_gather_scatter",
})
_NO_BIAS_POLICIES = frozenset({
    "MmadAtlasA2Streamk",
    "MatmulGatherScatterSimt",
    "tla_dsl",
    GATHER_SCATTER_FULL_LOAD_A,
})


def dtype_name(dtype: str) -> str:
    return _DTYPE_ALIASES.get(dtype.lower(), dtype.lower())


def packed_bytes(elements: int, dtype: str) -> int:
    # MX scale storage has its own allocation and transfer ledger.
    return ceil_div(elements * int(2 * dtype_bytes(dtype_name(dtype))), 2)


def unmodeled(template: str, reason: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability=template, entry="template_catalog", code=reason,
        message=f"{template}: {reason}",
    )


@dataclass(frozen=True, slots=True)
class CatlassProblem:
    m: int
    n: int
    k: int
    dtype_a: str = "bf16"
    dtype_b: str = "bf16"
    dtype_c: str = "bf16"
    dtype_acc: str = "fp32"
    groups: tuple[int, ...] = ()
    a_id: str = "a"
    b_id: str = "b"
    c_id: str = "c"
    has_bias: bool = False
    mx_mode: Slot[str] = EMPTY_SLOT
    indices: Slot[tuple[int, ...]] = EMPTY_SLOT
    physical_m: Slot[int] = EMPTY_SLOT
    indices_id: str = "indices"
    b_base_byte: int = 0
    b_version: int = 0

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.m, self.n, self.k)):
            raise ModelingError("catlass_problem_shape_invalid")
        if self.groups and (any(type(n) is not int or n < 0 for n in self.groups) or sum(self.groups) != self.m):
            raise ModelingError("catlass_group_rows_invalid")
        if len({self.a_id, self.b_id, self.c_id}) != _MATRIX_SHAPE_RANK or not all((self.a_id, self.b_id, self.c_id)):
            raise ModelingError("catlass_operand_id_invalid")
        if type(self.b_base_byte) is not int or self.b_base_byte < 0:
            raise ModelingError("catlass_operand_offset_invalid")
        if type(self.b_version) is not int or self.b_version < 0:
            raise ModelingError("catlass_operand_version_invalid")
        if self.physical_m.present and (
            type(self.physical_m.value) is not int or self.physical_m.value < (1 if self.groups else self.m)
        ):
            raise ModelingError("catlass_physical_row_count_invalid")
        if self.indices.present and (
            len(self.indices.value) != self.m or any(type(i) is not int or i < 0 for i in self.indices.value)
            or (self.physical_m.present and max(self.indices.value) >= self.physical_m.value)
            or not self.indices_id or self.indices_id in {self.a_id, self.b_id, self.c_id}
        ):
            raise ModelingError("catlass_gather_scatter_indices_invalid")

    @property
    def output_rows(self) -> int:
        if self.physical_m.present:
            return self.physical_m.value
        return max(self.m, max(self.indices.value_or(()), default=-1) + 1)


_T = TypeVar("_T", int, str, bool)


def _problem_scalar(value: JsonValue, expected: type[_T], field: str) -> _T:
    if type(value) is expected and isinstance(value, expected):
        return value
    raise ModelingError(f"catlass_problem_field_invalid:{field}")


def _problem_rows(value: JsonValue, field: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ModelingError(f"catlass_problem_field_invalid:{field}")
    return tuple(_problem_scalar(item, int, field) for item in value)


def matrix_problem(problem: Mapping[str, JsonValue]) -> CatlassProblem:
    """Decode a CATLASS declaration from the replay input."""
    allowed = {
        "m", "n", "k", "dtype_a", "dtype_b", "dtype_c", "dtype_acc", "groups",
        "a_id", "b_id", "c_id", "has_bias", "mx_mode", "indices", "physical_m",
        "indices_id", "b_base_byte", "b_version",
    }
    if unknown := problem.keys() - allowed:
        raise ModelingError(f"catlass_problem_fields_unknown:{','.join(sorted(unknown))}")
    mx_mode = problem.get("mx_mode", JsonNull.NULL)
    indices = problem.get("indices", JsonNull.NULL)
    physical_m = problem.get("physical_m", JsonNull.NULL)
    return CatlassProblem(
        _problem_scalar(problem["m"], int, "m"), _problem_scalar(problem["n"], int, "n"),
        _problem_scalar(problem["k"], int, "k"),
        dtype_a=_problem_scalar(problem.get("dtype_a", "bf16"), str, "dtype_a"),
        dtype_b=_problem_scalar(problem.get("dtype_b", "bf16"), str, "dtype_b"),
        dtype_c=_problem_scalar(problem.get("dtype_c", "bf16"), str, "dtype_c"),
        dtype_acc=_problem_scalar(problem.get("dtype_acc", "fp32"), str, "dtype_acc"),
        groups=_problem_rows(problem["groups"], "groups") if "groups" in problem else (),
        a_id=_problem_scalar(problem.get("a_id", "a"), str, "a_id"),
        b_id=_problem_scalar(problem.get("b_id", "b"), str, "b_id"),
        c_id=_problem_scalar(problem.get("c_id", "c"), str, "c_id"),
        has_bias=_problem_scalar(problem.get("has_bias", False), bool, "has_bias"),
        mx_mode=EMPTY_SLOT if mx_mode is JsonNull.NULL else Slot.of(_problem_scalar(mx_mode, str, "mx_mode")),
        indices=EMPTY_SLOT if indices is JsonNull.NULL else Slot.of(_problem_rows(indices, "indices")),
        physical_m=EMPTY_SLOT if physical_m is JsonNull.NULL else Slot.of(_problem_scalar(physical_m, int, "physical_m")),
        indices_id=_problem_scalar(problem.get("indices_id", "indices"), str, "indices_id"),
        b_base_byte=_problem_scalar(problem["b_base_byte"], int, "b_base_byte") if "b_base_byte" in problem else 0,
        b_version=_problem_scalar(problem["b_version"], int, "b_version") if "b_version" in problem else 0,
    )


_GROUPED_MATRIX_FAMILIES = frozenset({
    "grouped_gemm", "grouped_matmul", "moe_grouped_gemm", "moe_ffn", "megamoe",
})
_ABI_MX_LINEAR_METHODS = MappingProxyType({"mx_fp8": "mxfp8", "mx_fp4": "mxfp4"})
_MX_SCALE_DTYPES = frozenset({"e8m0", "fp8_e8m0"})


def _resolve_op_catlass_precisions(
    op: OpSpec,
    *,
    is_direct_arch: bool,
) -> LookupResult[tuple[str, str, str, str, Slot[str]]]:
    """Resolve ``(dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode)`` strictly from typed ``OpSpec`` fields."""
    if op.precision_abi.present:
        p_abi = op.precision_abi.value
        output_dtype = p_abi.output_dtype or op.dtype
        if not output_dtype.strip():
            raise ModelingError(f"catlass_output_dtype_required:{op.op_id}")
        dtype_a = dtype_name(p_abi.input_dtype)
        dtype_b = dtype_name(p_abi.weight_dtype or p_abi.input_dtype)
        dtype_c = dtype_name(output_dtype)
        dtype_acc = dtype_name(p_abi.accum_dtype or ("int32" if dtype_a == "int8" else "fp32"))
        scale_dt = dtype_name(p_abi.weight_scale_dtype) if p_abi.weight_scale_dtype else ""
        is_mx_block = bool(p_abi.weight_block) and p_abi.weight_block[-1] == MX_SCALE_GROUP
        is_mx_group = p_abi.act_group_size == MX_SCALE_GROUP or is_mx_block
        abi_mx = _ABI_MX_LINEAR_METHODS.get(p_abi.linear_method)
        needs_mx = (
            abi_mx is not None
            or p_abi.activation_quant_mode == "dynamic_mx32"
            or (scale_dt in _MX_SCALE_DTYPES and is_mx_group)
        )
        mx_mode: Slot[str] = EMPTY_SLOT
        if needs_mx:
            if dtype_a in _MX_FP8_DTYPES and dtype_b in _MX_FP8_DTYPES:
                mx_mode = Slot.of("mxfp8")
            elif dtype_a in _MX_FP4_DTYPES and dtype_b in _MX_FP4_DTYPES:
                mx_mode = Slot.of("mxfp4")
            elif dtype_a in (_MX_FP8_DTYPES | {"int8"}) and dtype_b in (_MX_FP4_DTYPES | {"int4"}):
                mx_mode = Slot.of("a8w4_mx")
            else:
                mx_mode = Slot.of(abi_mx) if abi_mx is not None else EMPTY_SLOT
        if p_abi.weight_scale_dtype and not mx_mode.present:
            return LookupResult.miss()
    else:
        if not op.dtype:
            return LookupResult.miss()
        dt = dtype_name(op.dtype)
        mx_mode = Slot.of(dt) if dt in _MX_MODES else EMPTY_SLOT
        dtype_a = "fp8_e4m3" if mx_mode.value_or("") == "mxfp8" else ("fp4_e2m1" if mx_mode.value_or("") == "mxfp4" else dt)
        dtype_b = dtype_a
        dtype_c = "bf16" if mx_mode.present else dt
        dtype_acc = "int32" if dtype_a == "int8" else "fp32"

    if mx_mode.present:
        if not is_direct_arch:
            return LookupResult.miss()
        return LookupResult.hit((dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode))

    if dtype_a != dtype_b:
        return LookupResult.miss()
    allowed_acc = _LEGACY_OPERAND_ACC.get((dtype_a, dtype_b))
    if allowed_acc is None and is_direct_arch:
        allowed_acc = _DIRECT_ONLY_OPERAND_ACC.get((dtype_a, dtype_b))
    if allowed_acc is None:
        return LookupResult.miss()
    if dtype_c not in _ALLOWED_OUTPUT_BY_ACC.get(allowed_acc, frozenset()):
        return LookupResult.miss()
    return LookupResult.hit((dtype_a, dtype_b, dtype_c, allowed_acc, EMPTY_SLOT))


def build_catlass_problem_from_op(
    op: OpSpec,
    *,
    layer_geometry: ResolvedLayerGeometry,
    arch_id: str,
) -> LookupResult[CatlassProblem]:
    """Build a single-source K2 ``CatlassProblem`` directly from ``OpSpec`` + ``ResolvedLayerGeometry``.

    Reads exact matrix dimensions from ``op.local_shape`` (with ``layer_geometry.hidden_size``
    fallback for 2D projections verified by FLOP conservation) and precision strictly from
    ``op.precision_abi`` / ``op.dtype``.
    """
    if not isinstance(layer_geometry, ResolvedLayerGeometry):
        raise ModelingError("catlass_layer_geometry_required")
    arch_norm = arch_id.strip()
    is_direct_arch = arch_norm in DIRECT_MATRIX_ARCH_IDS
    is_legacy_arch = arch_norm in LEGACY_MATRIX_ARCH_IDS
    if not (is_direct_arch or is_legacy_arch):
        return LookupResult.miss()
    if op.source_boundary == "call" or op.link_bytes or op.vector_ops or op.family in _GROUPED_MATRIX_FAMILIES:
        return LookupResult.miss()
    if op.layer >= 0 and op.layer != layer_geometry.layer_index:
        return LookupResult.miss()

    shape = tuple(int(dim) for dim in op.local_shape)
    actual_flops = sum(entry.flops for entry in op.matrix_flops_typed) if op.matrix_flops_typed else op.flops
    if len(shape) == _MATRIX_SHAPE_RANK and min(shape) > 0:
        m, n, k = shape
    elif (
        len(shape) == 2
        and min(shape) > 0
        and layer_geometry.hidden_size > 0
        and actual_flops == 2 * shape[0] * shape[1] * layer_geometry.hidden_size
    ):
        m, n, k = shape[0], shape[1], layer_geometry.hidden_size
    else:
        return LookupResult.miss()

    if actual_flops != 2 * m * n * k:
        return LookupResult.miss()

    precisions = _resolve_op_catlass_precisions(op, is_direct_arch=is_direct_arch)
    if not precisions.found:
        return LookupResult.miss()
    dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode = precisions.value
    return LookupResult.hit(CatlassProblem(
        m=m,
        n=n,
        k=k,
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        dtype_c=dtype_c,
        dtype_acc=dtype_acc,
        a_id=f"{op.op_id}:a",
        b_id=f"{op.op_id}:b",
        c_id=f"{op.op_id}:c",
        has_bias=False,
        mx_mode=mx_mode,
    ))


def should_elide_l1_reload(
    prev_addr: str, prev_coord: tuple[int, ...], next_addr: str, next_coord: tuple[int, ...],
    enable_l1_resident: bool,
) -> bool:
    return bool(enable_l1_resident and prev_addr == next_addr and prev_coord == next_coord)


def swizzle_block_coord(task_idx: int, gm: int, gn: int, direction: str, offset: int) -> tuple[int, int]:
    if min(gm, gn, offset) < 1 or task_idx < 0 or direction not in {"Zn", "Nz"}:
        raise ModelingError("catlass_swizzle_geometry_invalid")
    major, minor = (gm, gn) if direction == "Zn" else (gn, gm)
    band, inner = divmod(task_idx % (gm * gn), offset * minor)
    width = min(offset, major - band * offset)
    orthogonal, strip = divmod(inner, width)
    if band % 2:
        orthogonal = minor - 1 - orthogonal
    along = band * offset + strip
    return (along, orthogonal) if direction == "Zn" else (orthogonal, along)


def wave_band_counts(gm: int, gn: int, c_act: int, direction: str, offset: int) -> tuple[int, int]:
    coords = (swizzle_block_coord(i, gm, gn, direction, offset) for i in range(min(c_act, gm * gn)))
    rows, cols = set(), set()
    for m, n in coords:
        rows.add(m)
        cols.add(n)
    return len(rows), len(cols)


@dataclass(frozen=True, slots=True)
class StreamKPartition:
    b_sk: int
    b_norm: int
    k_base: int
    k_rem: int
    intervals: tuple[tuple[int, int], ...]
    partial_counts: tuple[int, ...]

    @property
    def partial_count(self) -> int:
        return sum(self.partial_counts)


def streamk_partition(b_tot: int, g_k: int, c_aic: int) -> StreamKPartition:
    if b_tot < 0 or min(g_k, c_aic) < 1:
        raise ModelingError("catlass_streamk_geometry_invalid")
    b_sk = b_tot % c_aic
    k_base, k_rem = divmod(b_sk * g_k, c_aic)
    intervals, counts = [], []
    start = 0
    for core in range(c_aic):
        end = start + k_base + (core < k_rem)
        intervals.append((start, end))
        counts.append(0 if end == start else (end - 1) // g_k - start // g_k + 1)
        start = end
    return StreamKPartition(b_sk, b_tot - b_sk, k_base, k_rem, tuple(intervals), tuple(counts))


def grouped_start_cores(groups: Iterable[int], n: int, tm: int, tn: int, cores: int) -> Iterator[tuple[int, int, int]]:
    if min(n, tm, tn, cores) < 1:
        raise ModelingError("catlass_grouped_geometry_invalid")
    start = 0
    for index, rows in enumerate(groups):
        if rows < 0:
            raise ModelingError("catlass_group_rows_invalid")
        if rows:
            loops = ceil_div(rows, tm) * ceil_div(n, tn)
            yield index, start, loops
            start = (start + loops) % cores


def finalize_routing_column_slices(n: int, tn: int, cores: int) -> tuple[tuple[int, int, int], ...]:
    """Return ``(core, col_start, col_width)`` slices matching ``ColumnBlockSwizzle``."""
    if min(n, tn, cores) < 1:
        raise ModelingError("catlass_grouped_geometry_invalid")
    blocks_per_core, tail_col = divmod(n, cores * tn)
    per_core_tail, remainder = divmod(tail_col, cores)
    tail_base = blocks_per_core * cores * tn
    slices: list[tuple[int, int, int]] = []
    for core in range(cores):
        for local in range(blocks_per_core):
            slices.append((core, (blocks_per_core * core + local) * tn, tn))
        tail_n = per_core_tail + (core < remainder)
        if tail_n > 0:
            tail_off = core * per_core_tail + min(core, remainder)
            slices.append((core, tail_base + tail_off, tail_n))
    return tuple(slices)


def mx_scale_bytes(m: int, k: int, factor: int) -> int:
    return (m * k // MX_SCALE_GROUP) * factor


def resolve_catlass_cube_mode(spec: CatlassKernelSpec) -> str:
    """Validate CATLASS operand/accumulator specialization and return its Cube compute mode."""
    a = dtype_name(spec.dtype_a)
    b = dtype_name(spec.dtype_b)
    acc = dtype_name(spec.dtype_acc)
    modern = spec.arch_tag == "Ascend950"
    if spec.mx_scale_group:
        if not modern:
            raise ModelingError("catlass_mx_requires_ascend950")
        if acc != "fp32":
            raise ModelingError(f"catlass_operand_accumulator_unsupported:{a}:{b}:{acc}")
        if spec.prologue_b.value_or("") == A8W4_PROLOGUE_B:
            if a not in _MX_FP8_DTYPES or b not in _MX_FP4_DTYPES:
                raise ModelingError("catlass_a8w4_operand_representation_invalid")
            return "mxfp8"
        if a in _MX_FP8_DTYPES and b in _MX_FP8_DTYPES:
            return "mxfp8"
        if a in _MX_FP4_DTYPES and b in _MX_FP4_DTYPES:
            return "mxfp4"
        raise ModelingError(f"catlass_mx_operand_pair_unsupported:{a}:{b}")
    if spec.prologue_b.value_or("") == A8W4_PROLOGUE_B:
        raise ModelingError("catlass_a8w4_requires_mx_scale")
    expected_acc = _LEGACY_OPERAND_ACC.get((a, b))
    if expected_acc is None and modern:
        expected_acc = _DIRECT_ONLY_OPERAND_ACC.get((a, b))
    if expected_acc is None or acc != expected_acc:
        raise ModelingError(f"catlass_operand_accumulator_unsupported:{a}:{b}:{acc}")
    return a


def _validate_policy_contract(
    spec: CatlassKernelSpec, p: CatlassProblem, modern: bool,
) -> None:
    name = spec.template_id
    pingpong = "MmadPingpong" if modern else ("MmadAtlasA2PingpongBias" if p.has_bias else "MmadAtlasA2Pingpong")
    if name == "catlass.mutex_block_mmad":
        if not modern:
            raise unmodeled(name, "catlass_mutex_requires_ascend950")
        if spec.dispatch_policy != "MmadPingpongMutex":
            raise ModelingError("catlass_mutex_dispatch_policy_required")
    if name == "catlass.a5_simt":
        if not spec.simt_thread_block_dim.present or spec.dispatch_policy not in {
            "MatmulGatherScatterSimt", "tla_dsl", FINALIZE_ROUTING_POLICY,
        }:
            raise ModelingError("catlass_simt_dispatch_policy_required")
    elif spec.simt_thread_block_dim.present:
        raise ModelingError("catlass_simt_thread_block_unexpected")
    expected_policy = {
        "catlass.basic_pingpong": pingpong,
        "catlass.mutex_block_mmad": "MmadPingpongMutex",
        "catlass.streamk": "StreamkMatmulTla" if modern else "MmadAtlasA2Streamk",
        "catlass.multi_core_splitk": pingpong,
        "catlass.swizzle": pingpong,
        "catlass.evg": pingpong,
        "catlass.grouped_slice_m": pingpong,
        "catlass.grouped_mx_swiglu_mx_quant": "MmadMx",
        "catlass.mx_matmul": "MmadA8W4Mx" if spec.prologue_b.value_or("") == A8W4_PROLOGUE_B else "MmadMx",
        "catlass.full_load_a_gather_scatter": GATHER_SCATTER_FULL_LOAD_A,
    }.get(name)
    if expected_policy is not None and spec.dispatch_policy != expected_policy:
        raise ModelingError(f"catlass_dispatch_policy_invalid:{name}:{spec.dispatch_policy}")
    if spec.has_bias and (name in _NO_BIAS_TEMPLATES or spec.dispatch_policy in _NO_BIAS_POLICIES):
        raise ModelingError("catlass_bias_unsupported_by_kernel")
    expected_scheduler = (
        "streamk" if name == "catlass.streamk"
        else "multi_core_splitk" if name == "catlass.multi_core_splitk"
        else "grouped_slice_m" if (name.startswith("catlass.grouped_") or spec.dispatch_policy == FINALIZE_ROUTING_POLICY)
        else "dataparallel"
    )
    if spec.scheduler != expected_scheduler:
        raise ModelingError(f"catlass_scheduler_invalid:{name}:{spec.scheduler}")
    expected_epilogues = {
        "catlass.evg": {"evg_gm", "evg_ub"},
        "catlass.grouped_mx_swiglu_mx_quant": {"grouped_swiglu_mx_quant"},
    }.get(name, {"finalize_routing"} if spec.dispatch_policy == FINALIZE_ROUTING_POLICY else {"none"})
    if spec.epilogue_kind not in expected_epilogues:
        raise ModelingError(f"catlass_epilogue_invalid:{name}:{spec.epilogue_kind}")
    mx_required = name in {"catlass.mx_matmul", "catlass.grouped_mx_swiglu_mx_quant"} or (
        spec.dispatch_policy == FINALIZE_ROUTING_POLICY
    )
    if bool(spec.mx_scale_group) != mx_required:
        raise ModelingError("catlass_scale_specialization_required")
    if spec.prologue_a.present or (
        spec.prologue_b.present and not (name == "catlass.mx_matmul" and spec.prologue_b.value_or("") == A8W4_PROLOGUE_B)
    ):
        raise ModelingError("catlass_prologue_unsupported")
    if spec.epilogue_kind == "grouped_swiglu_mx_quant":
        if (not p.groups or len(p.groups) > SWIGLU_MAX_GROUPS
                or p.n % SWIGLU_N_ALIGNMENT or spec.l1_tile_shape[1] % MX_SCALE_GROUP):
            raise ModelingError("catlass_swiglu_gate_up_tiles_misaligned")
        if (dtype_name(spec.dtype_a) not in _MX_FP8_DTYPES
                or dtype_name(spec.dtype_b) not in _MX_FP8_DTYPES
                or dtype_name(spec.dtype_c) not in _MX_FP8_DTYPES):
            raise ModelingError("catlass_grouped_swiglu_requires_fp8_operands_and_output")
    elif spec.dispatch_policy == FINALIZE_ROUTING_POLICY:
        if not p.groups or not p.indices.present:
            raise ModelingError("catlass_finalize_routing_requires_grouped_indices")
        if (dtype_name(spec.dtype_a) not in _MX_FP8_DTYPES
                or dtype_name(spec.dtype_b) not in _MX_FP8_DTYPES
                or dtype_name(spec.dtype_c) != "fp32"):
            raise ModelingError("catlass_finalize_routing_requires_fp8_mx_and_fp32_output")
    elif spec.dispatch_policy not in GATHER_SCATTER_POLICIES:
        acc, out = dtype_name(spec.dtype_acc), dtype_name(spec.dtype_c)
        if out not in _ALLOWED_OUTPUT_BY_ACC.get(acc, frozenset()):
            raise ModelingError(f"catlass_output_dtype_unsupported:{acc}:{out}")


def _validate_a8w4_prologue(spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec) -> None:
    if not datapath.has_ub_to_l1:
        raise unmodeled(spec.template_id, "catlass_a8w4_requires_ub_to_l1")
    tm, tn, tk = spec.l1_tile_shape
    k_sub = tk // _SUBBLOCK_COUNT
    out_bytes = ceil_div(tn, _NZ_FRACTAL_N) * _NZ_FRACTAL_N * k_sub
    in_bytes = packed_bytes(tn * k_sub, spec.dtype_b)
    if out_bytes > A8W4_PROLOGUE_SLOT_BYTES or in_bytes > A8W4_PROLOGUE_SLOT_BYTES:
        raise ModelingError("catlass_a8w4_prologue_slot_exceeded")
    g_m = sum(ceil_div(rows, tm) for rows in p.groups) if p.groups else ceil_div(p.m, tm)
    g_n = ceil_div(p.n, tn)
    aiv_pairs = dict(datapath.aic_aiv_pairs)
    for aic in range(min(spec.aic_budget, g_m * g_n)):
        lanes = tuple(v for v in aiv_pairs.get(aic, ()) if v < spec.aiv_budget)
        if len(lanes) != _SUBBLOCK_COUNT:
            raise ModelingError(f"catlass_a8w4_requires_two_subblocks:{aic}")
        for lane in lanes:
            datapath.route("ub", "l1", A8W4_EXPANDED_B_DTYPE, Slot.of((lane, aic)))


def _validate_mx_spec(spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec) -> None:
    name = spec.template_id
    a8w4 = spec.prologue_b.value_or("") == A8W4_PROLOGUE_B
    if spec.mx_scale_group != MX_SCALE_GROUP or spec.scale_layout.value_or("") != MX_SCALE_LAYOUT or spec.l1_scale_factor_k < 1:
        raise ModelingError("catlass_mx_scale_geometry_invalid")
    if spec.layout_c != "RowMajor":
        raise ModelingError(f"catlass_mx_layout_c_unsupported:{spec.layout_c}")
    if spec.l1_tile_shape[-1] % MX_BASEK_FACTOR or spec.l0_tile_shape[-1] % MX_BASEK_FACTOR:
        raise ModelingError("catlass_mx_tile_k_alignment_invalid")
    if (spec.stages[0] + spec.stages[1] + spec.has_bias > _MX_EVENT_LIMIT
            or spec.stages[2] + spec.stages[3] + spec.has_bias > _MX_EVENT_LIMIT):
        raise ModelingError("catlass_mx_event_ids_exhausted")
    cube_mode = resolve_catlass_cube_mode(spec)
    if p.mx_mode.value_or("") == "a8w4_mx" and not a8w4:
        raise ModelingError("catlass_a8w4_prologue_required")
    if p.mx_mode.value_or("") in {"mxfp8", "mxfp4"} and (a8w4 or p.mx_mode.value != cube_mode):
        raise ModelingError("catlass_mx_mode_operand_mismatch")
    arch = datapath.compute_arch.declared
    if not arch.present or not arch.value.supports_native("matrix", cube_mode, Slot.of("fp32")):
        raise unmodeled(name, f"catlass_native_mx_mode_unsupported:{cube_mode}")
    if a8w4:
        _validate_a8w4_prologue(spec, p, datapath)
    if spec.dispatch_policy == FINALIZE_ROUTING_POLICY:
        aiv_pairs = dict(datapath.aic_aiv_pairs)
        active_aics = sorted({c for c, _, _ in finalize_routing_column_slices(p.n, spec.l1_tile_shape[1], spec.aic_budget)})
        for aic in active_aics:
            lanes = tuple(v for v in aiv_pairs.get(aic, ()) if v < spec.aiv_budget)
            if len(lanes) != _SUBBLOCK_COUNT:
                raise ModelingError(f"catlass_finalize_routing_requires_two_subblocks:{aic}")


def validate_catlass_spec(spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec) -> None:
    name = spec.template_id
    if name not in _CATLASS_SYMBOLS or datapath.arch_id not in LEGACY_MATRIX_ARCH_IDS | DIRECT_MATRIX_ARCH_IDS:
        raise unmodeled(name, "catlass_template_or_architecture_unsupported")
    modern = datapath.arch_id in DIRECT_MATRIX_ARCH_IDS
    if spec.arch_tag != ("Ascend950" if modern else "AtlasA2"):
        raise unmodeled(name, "catlass_spec_architecture_mismatch")
    if not (1 <= spec.aic_budget <= datapath.aic_count and 0 <= spec.aiv_budget <= datapath.aiv_count):
        raise ModelingError("catlass_core_budget_invalid")
    if len(spec.stages) != _RING_COUNT or min(spec.stages) < 1:
        raise ModelingError("catlass_ring_depths_invalid")
    if any(len(s) != _MATRIX_SHAPE_RANK or min(s) < 1 for s in (spec.l1_tile_shape, spec.l0_tile_shape)):
        raise ModelingError("catlass_tile_shape_invalid")
    m, n, k = spec.l1_tile_shape
    micro_m, micro_n, micro_k = spec.l0_tile_shape
    if (m, n) != (micro_m, micro_n) or micro_k > k:
        raise ModelingError("catlass_l1_l0_tile_mismatch")
    if spec.simt_thread_block_dim.present:
        if not modern or datapath.simt_ub_carveout_bytes <= 0:
            raise unmodeled(name, "catlass_simt_capability_missing")
        dims = spec.simt_thread_block_dim.value
        limit = SIMT_CATLASS_MAX_THREADS if spec.dispatch_policy == "MatmulGatherScatterSimt" else SIMT_TLA_MAX_THREADS
        if len(dims) != _MATRIX_SHAPE_RANK or min(dims) < 1 or prod(dims) > limit or not spec.aiv_budget:
            raise ModelingError("catlass_simt_thread_block_invalid")
    _validate_policy_contract(spec, p, modern)
    indexed = spec.dispatch_policy in GATHER_SCATTER_POLICIES
    finalize_routing = spec.dispatch_policy == FINALIZE_ROUTING_POLICY
    if (p.indices.present or p.physical_m.present) and not (indexed or finalize_routing):
        raise ModelingError("catlass_indexed_operands_require_gather_scatter")
    if indexed:
        if p.has_bias or spec.has_bias or p.groups:
            raise ModelingError("catlass_gather_scatter_requires_single_unbiased_product")
        for operands in (p, spec):
            if any(dtype_name(dtype) != "fp16" for dtype in (operands.dtype_a, operands.dtype_b, operands.dtype_c)):
                raise ModelingError("catlass_gather_scatter_requires_fp16")
            if dtype_name(operands.dtype_acc) != "fp32":
                raise ModelingError("catlass_gather_scatter_requires_fp32_accumulator")
        if (spec.layout_a, spec.layout_b, spec.layout_c) != ("RowMajor",) * _MATRIX_SHAPE_RANK:
            raise ModelingError("catlass_gather_scatter_requires_row_major")
    else:
        validate_operand_precisions(spec, p)
    if spec.dispatch_policy == GATHER_SCATTER_FULL_LOAD_A and (
        name != "catlass.full_load_a_gather_scatter" or spec.simt_thread_block_dim.present
        or not full_load_a_eligible(p, datapath) or spec.l1_tile_shape[-1] != p.k or not spec.aiv_budget
    ):
        raise ModelingError("catlass_full_load_a_geometry_invalid")
    if spec.enable_unit_flag and spec.stages[-1] != 1:
        raise ModelingError("catlass_unit_flag_requires_single_l0c_stage")
    if spec.dispatch_policy == "MmadPingpongMutex" and sum(spec.stages) + 2 * spec.has_bias > MAX_MUTEX_IDS:
        raise ModelingError("catlass_mutex_ids_exhausted")
    l1a_depth, l1b_depth, l0a_depth, l0b_depth, l0c_depth = spec.stages
    if name == "catlass.basic_pingpong" and (
        len({l1a_depth, l1b_depth, l0a_depth, l0b_depth}) != 1 or l0c_depth != 1
    ):
        raise ModelingError("catlass_pingpong_requires_common_stage_count")
    if spec.swizzle_offset < 1 or spec.swizzle_direction not in {"Zn", "Nz"}:
        raise ModelingError("catlass_swizzle_geometry_invalid")
    if spec.scheduler == "multi_core_splitk":
        g_k = ceil_div(p.k, spec.l1_tile_shape[-1])
        if not 2 <= spec.splitk_factor <= min(g_k, spec.aic_budget):
            raise ModelingError("catlass_splitk_factor_invalid")
    elif spec.splitk_factor != 1:
        raise ModelingError("catlass_splitk_factor_requires_splitk_scheduler")
    if bool(p.groups) != (spec.scheduler == "grouped_slice_m"):
        raise ModelingError("catlass_grouped_problem_requires_grouped_scheduler")
    if (not spec.aiv_budget
            and (spec.epilogue_kind != "none" or spec.scheduler in {"streamk", "multi_core_splitk"})):
        raise ModelingError("catlass_epilogue_requires_aiv")
    if spec.epilogue_kind in {"evg_ub", "grouped_swiglu_mx_quant"} and not datapath.has_l0c_to_ub:
        raise unmodeled(name, "catlass_direct_epilogue_requires_l0c_to_ub")
    if p.mx_mode.present:
        if p.mx_mode.value not in _MX_MODES:
            raise ModelingError(f"catlass_mx_mode_unknown:{p.mx_mode.value}")
        if not spec.mx_scale_group:
            raise ModelingError("catlass_scale_specialization_required")
    if spec.mx_scale_group:
        _validate_mx_spec(spec, p, datapath)
    else:
        if spec.scale_layout.present or spec.l1_scale_factor_k != 0:
            raise ModelingError("catlass_mx_scale_geometry_invalid")
        resolve_catlass_cube_mode(spec)
        if not spec.simt_thread_block_dim.present:
            arch = datapath.compute_arch.declared
            a, b, acc = dtype_name(spec.dtype_a), dtype_name(spec.dtype_b), dtype_name(spec.dtype_acc)
            if arch.present and arch.value.has_native_modes() and not (
                arch.value.supports_native("matrix", a, Slot.of(acc))
                and arch.value.supports_native("matrix", b, Slot.of(acc))
            ):
                raise unmodeled(name, f"catlass_native_matrix_mode_unsupported:{a}:{b}:{acc}")


def validate_operand_precisions(spec: CatlassKernelSpec, p: CatlassProblem) -> None:
    for field_name, declared, supplied in (
        ("dtype_a", spec.dtype_a, p.dtype_a),
        ("dtype_b", spec.dtype_b, p.dtype_b),
        ("dtype_c", spec.dtype_c, p.dtype_c),
        ("dtype_acc", spec.dtype_acc, p.dtype_acc),
    ):
        if dtype_name(declared) != dtype_name(supplied):
            raise ModelingError(f"catlass_spec_problem_{field_name}_mismatch")
    if bool(spec.has_bias) != bool(p.has_bias):
        raise ModelingError("catlass_spec_problem_bias_mismatch")


def _workspace_bytes(
    template_id: str, p: CatlassProblem, tile: tuple[int, int, int], aic: int, split: int,
    policy: str, epilogue: str,
) -> int:
    m, n, _ = tile
    acc = packed_bytes(p.m * p.n, p.dtype_acc)
    if epilogue == "evg_gm":
        return acc
    if epilogue == "finalize_routing":
        return packed_bytes(m * n * aic, p.dtype_c)
    if template_id == "catlass.multi_core_splitk":
        return acc * split
    if template_id == "catlass.streamk":
        slots = STREAMK_PARTIAL_SLOTS_PER_CORE * aic
        partials = packed_bytes(m * n * slots, p.dtype_acc)
        return max(partials, STREAMK_TLA_MIN_WORKSPACE) if policy == "StreamkMatmulTla" else partials
    return 0


def _paired_aiv(spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec, owner: int) -> int:
    pairs = dict(datapath.aic_aiv_pairs)
    candidates = tuple(aiv for aiv in pairs.get(owner, ()) if aiv < spec.aiv_budget)
    if not candidates:
        raise ModelingError(f"catlass_epilogue_owner_unpaired:{owner}")
    return candidates[0]


def _is_simt_matrix(spec: CatlassKernelSpec) -> bool:
    return spec.simt_thread_block_dim.present and spec.dispatch_policy != FINALIZE_ROUTING_POLICY


def _scale(spec: CatlassKernelSpec, elements: int, *, l1: bool = False) -> int:
    if not spec.mx_scale_group:
        return 0
    if l1:
        return mx_scale_bytes(1, elements, spec.l1_scale_factor_k)
    return ceil_div(elements, MX_SCALE_GROUP)


def _compute_b(spec: CatlassKernelSpec) -> str:
    return A8W4_EXPANDED_B_DTYPE if spec.prologue_b.value_or("") == A8W4_PROLOGUE_B else dtype_name(spec.dtype_b)


def _cube_dtype(spec: CatlassKernelSpec) -> str:
    return resolve_catlass_cube_mode(spec)


def _visitor_buffers(spec: CatlassKernelSpec, tm: int, tn: int) -> tuple[LiveBufferSpec, ...]:
    nodes = evg_order(spec.evg_tree)
    alias = {node.node_id: "accumulator" if node.kind == "acc_load" else node.node_id for node in nodes}
    ends: defaultdict[str, int] = defaultdict(int)
    for index, node in enumerate(nodes, 1):
        for source in node.inputs:
            ends[alias[source]] = max(ends[alias[source]], index + 1)
    final = len(nodes) + 1
    elements = tm * tn
    buffers = [LiveBufferSpec(
        "visitor:accumulator", "ub", packed_bytes(elements, spec.dtype_acc), 0,
        ends.get("accumulator", final), owner_kind="aiv", slots=2,
        alignment_bytes=_NOMINAL_BUFFER_ALIGNMENT,
    )]
    for index, node in enumerate(nodes, 1):
        if node.kind in {"acc_load", "aux_store"}:
            continue
        count = tn if node.kind == "row_broadcast" else tm if node.kind == "col_broadcast" else elements
        buffers.append(LiveBufferSpec(
            f"visitor:{node.node_id}", "ub", packed_bytes(count, node.dtype), index,
            ends.get(node.node_id, final), owner_kind="aiv", slots=2,
            alignment_bytes=_NOMINAL_BUFFER_ALIGNMENT,
        ))
    return tuple(buffers)


def _axis_tile_counts(extent: int, tile: int) -> tuple[tuple[int, int], ...]:
    full, rem = divmod(extent, tile)
    out = []
    if full > 0:
        out.append((tile, full))
    if rem > 0:
        out.append((rem, 1))
    return tuple(out)


def _total_issued_ops(spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec) -> int:
    """Compute exact total issued Cube FLOPs across full and tail microtiles."""
    if _is_simt_matrix(spec):
        return 0
    tm, tn, tk = spec.l1_tile_shape
    micro_k = spec.l0_tile_shape[-1]
    m_counts: Counter[int] = Counter()
    for rows in (p.groups if p.groups else (p.m,)):
        if rows > 0:
            for dim, mult in _axis_tile_counts(rows, tm):
                m_counts[dim] += mult
    n_counts: Counter[int] = Counter()
    if spec.epilogue_kind == "finalize_routing":
        for _, _, col_w in finalize_routing_column_slices(p.n, tn, spec.aic_budget):
            n_counts[col_w] += 1
    elif spec.epilogue_kind == "grouped_swiglu_mx_quant":
        for dim, mult in _axis_tile_counts(p.n // _SUBBLOCK_SPLIT, tn):
            n_counts[dim] += _SUBBLOCK_SPLIT * mult
    else:
        for dim, mult in _axis_tile_counts(p.n, tn):
            n_counts[dim] += mult
    k_counts: Counter[int] = Counter()
    for k_len, panel_mult in _axis_tile_counts(p.k, tk):
        for u_k, u_mult in _axis_tile_counts(k_len, micro_k):
            k_counts[u_k] += panel_mult * u_mult
    total = 0
    for m_dim, mc in m_counts.items():
        for n_dim, nc in n_counts.items():
            for u_k, kc in k_counts.items():
                total += mc * nc * kc * _issued_ops(m_dim, n_dim, u_k, spec, datapath)
    return total


def solve_catlass_tile(
    spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, *,
    memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT, die: int = 0,
) -> TileSolution:
    validate_catlass_spec(spec, p, datapath)
    tm, tn, tk = spec.l1_tile_shape
    lm, ln, lk = spec.l0_tile_shape
    g_m = sum(ceil_div(rows, tm) for rows in p.groups) if p.groups else ceil_div(p.m, tm)
    g_n = ceil_div(p.n, tn)
    simt = _is_simt_matrix(spec)
    slots = spec.stages
    sizes = (
        ("l1a", "l1", tm * tk, spec.dtype_a, slots[0]),
        ("l1b", "l1", tn * tk, _compute_b(spec), slots[1]),
        ("l0a", "l0a", lm * lk, spec.dtype_a, slots[2]),
        ("l0b", "l0b", ln * lk, _compute_b(spec), slots[-2]),
        ("l0c", "l0c", lm * ln, spec.dtype_acc, slots[-1]),
    )
    buffers = tuple(
        LiveBufferSpec(name, pool, packed_bytes(elements, dtype), 0, 1, owner_kind="aic", slots=depth,
                       scale_bytes=_scale(spec, elements, l1=pool == "l1") if pool != "l0c" else 0)
        for name, pool, elements, dtype, depth in sizes
    ) if not simt else ()
    if spec.has_bias and not simt:
        bias_dtype = "bf16" if spec.epilogue_kind == "finalize_routing" else spec.dtype_acc
        buffers += (LiveBufferSpec("bias", "l1", packed_bytes(tn, bias_dtype), 0, 1, owner_kind="aic"),)
    if spec.evg_tree:
        buffers += _visitor_buffers(spec, tm, tn)
    if spec.prologue_b.value_or("") == A8W4_PROLOGUE_B:
        buffers += (LiveBufferSpec(
            "packed_and_decompressed_b", "ub", A8W4_PROLOGUE_UB_SLOT_BYTES, 0, 1,
            owner_kind="aiv", slots=slots[1],
        ),)
    if spec.epilogue_kind == "grouped_swiglu_mx_quant":
        elems = ceil_div(tm, _SUBBLOCK_SPLIT) * tn
        scale_elems = ceil_div(elems, MX_SCALE_GROUP)
        peak = (
            _SWIGLU_SUB_BANKS * packed_bytes(elems, spec.dtype_acc)
            + packed_bytes(elems, spec.dtype_c)
            + scale_elems
            + packed_bytes(elems, "bf16")
            + _SWIGLU_AUX_SCALE_BUFFERS * packed_bytes(scale_elems, "fp16")
            + tm * _NOMINAL_BUFFER_ALIGNMENT
        )
        buffers += (LiveBufferSpec("gate_up", "ub", peak, 0, 1, owner_kind="aiv"),)
    if spec.epilogue_kind == "finalize_routing":
        elem_c_bytes = packed_bytes(1, spec.dtype_c)
        brcb_lanes = _FINALIZE_ONE_DATA_BLOCK_BYTES // elem_c_bytes
        ub_gmm = tm * ceil_div(tn, _SUBBLOCK_SPLIT) * elem_c_bytes
        ub_idx = tm * packed_bytes(1, "int64")
        ub_logit = tm * elem_c_bytes
        ub_bytes = ub_gmm + ub_idx + ub_logit + ub_logit * brcb_lanes
        buffers += (LiveBufferSpec("finalize_routing_ub", "ub", ub_bytes, 0, 1, owner_kind="aiv"),)
    if simt:
        threads = prod(spec.simt_thread_block_dim.value)
        pinned = spec.dispatch_policy == "MatmulGatherScatterSimt"
        ub_bytes = GATHER_SCATTER_SIMT_UB_BYTES if pinned else packed_bytes(threads, spec.dtype_acc)
        buffers += (LiveBufferSpec("simt_kernel_ub", "ub", ub_bytes, 0, 1, owner_kind="aiv"),)
    if spec.dispatch_policy == GATHER_SCATTER_FULL_LOAD_A:
        buffers += (LiveBufferSpec("full_load_gather_scatter", "ub", GATHER_SCATTER_FULL_LOAD_UB_BYTES,
                                   0, 1, owner_kind="aiv"),)
        for core in range(min(spec.aic_budget, g_m * g_n)):
            lane = _paired_aiv(spec, datapath, core)
            datapath.route("l0c", "ub", spec.dtype_acc, Slot.of((core, lane)), Slot.of((tm, tn)))
            if p.k <= GATHER_SCATTER_AIV_MAX_K:
                datapath.route("ub", "l1", spec.dtype_a, Slot.of((lane, core)))
    if spec.epilogue_kind == "finalize_routing":
        eff_g_n = len(finalize_routing_column_slices(p.n, tn, spec.aic_budget))
    elif spec.epilogue_kind == "grouped_swiglu_mx_quant":
        eff_g_n = ceil_div(p.n // _SUBBLOCK_SPLIT, tn)
    else:
        eff_g_n = g_n
    if spec.epilogue_kind in {"evg_ub", "grouped_swiglu_mx_quant"}:
        owners = min(spec.aic_budget, g_m * eff_g_n)
        for aic in range(owners):
            datapath.route("l0c", "ub", dtype_name(spec.dtype_acc),
                           Slot.of((aic, _paired_aiv(spec, datapath, aic))), Slot.of((tm, tn)))
    work_items = (
        p.m * ceil_div(p.n, SIMT_WARP_SIZE)
        if spec.dispatch_policy == "MatmulGatherScatterSimt"
        else g_m * eff_g_n * spec.splitk_factor
    )
    owner_budget = spec.aiv_budget if simt else spec.aic_budget
    candidate = TileCandidate(
        "resident_1pass", TileShape(lm, ln, lk), max(slots), (spec.aic_budget, spec.aiv_budget),
        work_items, ceil_div(work_items, owner_budget),
        buffers, logical_flops=2 * p.m * p.n * p.k,
        issued_flops=_total_issued_ops(spec, p, datapath),
        uses_simt=spec.simt_thread_block_dim.present,
        native_mode=_cube_dtype(spec), owner_axis="aiv" if simt else "aic",
    )
    return solve_template_tile(datapath, spec.template_id, candidate, state=memory_view, die=die)


def _issued_ops(m: int, n: int, k: int, spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec) -> int:
    if spec.mx_scale_group:
        k = ceil_div(k, MX_BASEK_FACTOR) * MX_BASEK_FACTOR
    native = next((wave for wave in datapath.subtile_wave if wave.native_mode == _cube_dtype(spec)), None)
    blocks = (native.independently_issuable_m, native.tile_n, native.tile_k) if native else (
        DEFAULT_INST_BLOCK_DIM, DEFAULT_INST_BLOCK_DIM, DEFAULT_INST_BLOCK_DIM
    )
    return 2 * prod(ceil_div(dim, block) * block for dim, block in zip((m, n, k), blocks, strict=True))



def enumerate_catlass_specs(
    p: CatlassProblem, datapath: DatapathCapabilitySpec, *,
    template_ids: Iterable[str] = CATLASS_TEMPLATE_IDS,
    l1_tiles: Iterable[tuple[int, int, int]] = DEFAULT_L1_TILES,
    l0_tiles: Slot[Iterable[tuple[int, int, int]]] = EMPTY_SLOT,
    stage_options: Slot[Iterable[tuple[int, int, int, int, int]]] = EMPTY_SLOT,
    swizzle_offsets: Iterable[int] = DEFAULT_SWIZZLE_OFFSETS,
    evg_tree: tuple[EvgVisitorNode, ...] = (),
    simt_variants: Iterable[str] = ("MatmulGatherScatterSimt", "tla_dsl", FINALIZE_ROUTING_POLICY),
    simt_thread_blocks: Iterable[tuple[int, int, int]] = (DEFAULT_SIMT_BLOCK,),
    aic_budget: Slot[int] = EMPTY_SLOT, aiv_budget: Slot[int] = EMPTY_SLOT,
    enable_unit_flag: bool = False, enable_l1_resident: bool = False,
) -> tuple[CatlassKernelSpec, ...]:
    """Return every feasible specialization of the caller's finite search space."""
    aic = aic_budget.value_or(datapath.aic_count)
    aiv = aiv_budget.value_or(datapath.aiv_count)
    if not (1 <= aic <= datapath.aic_count and 0 <= aiv <= datapath.aiv_count):
        raise ModelingError("catlass_core_budget_invalid")
    stages_override = Slot.of(tuple(stage_options.value)) if stage_options.present else EMPTY_SLOT
    swizzle_offsets = tuple(swizzle_offsets)
    simt_variants, simt_thread_blocks = tuple(simt_variants), tuple(simt_thread_blocks)
    micro_tiles_override = Slot.of(tuple(l0_tiles.value)) if l0_tiles.present else EMPTY_SLOT
    tiles = tuple(l1_tiles)
    if any(len(tile) != _MATRIX_SHAPE_RANK or min(tile) < 1 for tile in tiles):
        raise ModelingError("catlass_tile_shape_invalid")
    modern = datapath.arch_id in DIRECT_MATRIX_ARCH_IDS
    dt_a, dt_b = dtype_name(p.dtype_a), dtype_name(p.dtype_b)
    is_mx_problem = bool(p.mx_mode.value_or("")) or dt_a in {"mxfp8", "mxfp4"} or dt_b in {"mxfp8", "mxfp4"}
    is_a8w4_problem = p.mx_mode.value_or("") == "a8w4_mx" or (
        not p.mx_mode.present and is_mx_problem and dt_a in _MX_FP8_DTYPES and dt_b in _MX_FP4_DTYPES
    )
    output: dict[CatlassKernelSpec, bool] = {}
    default_swizzles: tuple[tuple[CatlassSwizzle, int], ...] = (("Zn", 1),)
    for name in template_ids:
        if name not in _CATLASS_SYMBOLS:
            raise ModelingError(f"catlass_template_unknown:{name}")
        if name == "catlass.evg" and not evg_tree:
            continue
        directions: tuple[CatlassSwizzle, ...] = ("Zn", "Nz")
        swizzles = tuple(product(directions, swizzle_offsets)) if name == "catlass.swizzle" else default_swizzles
        simt = name == "catlass.a5_simt"
        policies = simt_variants if simt else ({
            "catlass.full_load_a_gather_scatter": GATHER_SCATTER_FULL_LOAD_A,
            "catlass.mutex_block_mmad": "MmadPingpongMutex",
            "catlass.streamk": "StreamkMatmulTla" if modern else "MmadAtlasA2Streamk",
            "catlass.mx_matmul": "MmadA8W4Mx" if is_a8w4_problem else "MmadMx",
            "catlass.grouped_mx_swiglu_mx_quant": "MmadMx",
        }.get(name, "MmadPingpong" if modern else (
            "MmadAtlasA2PingpongBias" if p.has_bias else "MmadAtlasA2Pingpong"
        )),)
        default_stages = (_MUTEX_STAGE_DEPTHS if name == "catlass.mutex_block_mmad" and not enable_unit_flag
                          else _DEFAULT_STAGE_DEPTHS)
        for policy in policies:
            grouped = name.startswith("catlass.grouped_") or policy == FINALIZE_ROUTING_POLICY
            mx = name in {"catlass.mx_matmul", "catlass.grouped_mx_swiglu_mx_quant"} or policy == FINALIZE_ROUTING_POLICY
            if bool(p.groups) != grouped or (mx != is_mx_problem):
                continue
            scheduler: CatlassScheduler
            if name == "catlass.streamk":
                scheduler = "streamk"
            elif name == "catlass.multi_core_splitk":
                scheduler = "multi_core_splitk"
            else:
                scheduler = "grouped_slice_m" if grouped else "dataparallel"
            a8w4 = name == "catlass.mx_matmul" and policy == "MmadA8W4Mx"
            epilogues_by_template: dict[str, tuple[CatlassEpilogue, ...]] = {
                "catlass.evg": ("evg_gm", "evg_ub") if datapath.has_l0c_to_ub else ("evg_gm",),
                "catlass.grouped_mx_swiglu_mx_quant": ("grouped_swiglu_mx_quant",),
            }
            epilogues = epilogues_by_template.get(name, ("finalize_routing",) if policy == FINALIZE_ROUTING_POLICY else ("none",))
            for l1, raw_stages, (direction, offset) in product(
                tiles, stages_override.value_or((default_stages,)), swizzles,
            ):
                tm, tn, tk = l1
                if policy == GATHER_SCATTER_FULL_LOAD_A:
                    tk = p.k
                    l1 = (tm, tn, tk)
                micro_tiles = micro_tiles_override.value_or(((tm, tn, min(tk, DEFAULT_L0_PANEL_K)),))
                splits = range(2, min(aic, ceil_div(p.k, tk)) + 1) if scheduler == "multi_core_splitk" else (1,)
                stages = raw_stages
                a_depth, b_depth, l0a_depth, l0b_depth, l0c_depth = raw_stages
                if policy == GATHER_SCATTER_FULL_LOAD_A:
                    stages = (1, b_depth, l0a_depth, l0b_depth, l0c_depth)
                if name == "catlass.basic_pingpong":
                    depth = min(a_depth, b_depth, l0a_depth, l0b_depth)
                    stages = (depth, depth, depth, depth, 1)
                for l0, split, epilogue, block in product(
                    micro_tiles, splits, epilogues, tuple(Slot.of(block) for block in simt_thread_blocks) if simt else (EMPTY_SLOT,),
                ):
                    refs = tuple(ref for ref in CATLASS_SOURCE_REFS if ref.symbol in (*_CATLASS_SYMBOLS[name], "Ascend950"))
                    spec = CatlassKernelSpec(
                        name, "Ascend950" if modern else "AtlasA2", policy,
                        p.dtype_a, p.dtype_b, p.dtype_c, p.dtype_acc,
                        "RowMajor", "ColumnMajor" if a8w4 else "RowMajor", "RowMajor",
                        EMPTY_SLOT, Slot.of(A8W4_PROLOGUE_B) if a8w4 else EMPTY_SLOT,
                        MX_SCALE_GROUP if mx else 0, Slot.of(MX_SCALE_LAYOUT) if mx else EMPTY_SLOT,
                        (A8W4_L1_SCALE_FACTOR_K if a8w4 else 1) if mx else 0,
                        l1, l0, stages, p.has_bias, enable_unit_flag, enable_l1_resident, scheduler,
                        split, offset, direction,
                        "disable" if grouped and all(rows <= tm for rows in p.groups) else "normal",
                        epilogue, evg_tree if name == "catlass.evg" else (),
                        _workspace_bytes(name, p, l1, aic, split, policy, epilogue),
                        block, aic, aiv, refs,
                    )
                    try:
                        solve_catlass_tile(spec, p, datapath)
                    except ModelingError as exc:
                        _LOGGER.debug("CATLASS candidate rejected %s: %s", spec, exc)
                    else:
                        output[spec] = True
    return tuple(output)
