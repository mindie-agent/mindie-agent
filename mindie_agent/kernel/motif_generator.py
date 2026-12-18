# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-room, model-agnostic, 10-second-compilable Ascend kernel motif starter generator.

Emits starter projects into a caller-specified target directory at runtime so no
`.asc` source files are ever committed inside the repository (100% CANN firewall
compliant).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    FieldKind,
    Parameter,
    ParameterABI,
    resolve_scaffold_sku,
)


class MotifKind(StrEnum):
    """Four universal, model-agnostic Ascend kernel starter motifs."""

    MIX_1C2V_GEMM_EPILOGUE = "mix_1c2v_gemm_epilogue"
    PAGED_GATHER_ATTN = "paged_gather_attn"
    STATEFUL_RECURRENCE = "stateful_recurrence"
    TRITON_VECTOR_FUSION = "triton_vector_fusion"


SUPPORTED_MOTIFS: tuple[MotifKind, ...] = tuple(MotifKind)
MAX_TRITON_SAFE_BLOCK_SIZE: int = 4096
MOTIF_MANIFEST_FILENAME: str = ".mindie_motif_manifest.json"
MOTIF_MANIFEST_SCHEMA: str = "mindie-motif-project/1"


@dataclass(frozen=True, slots=True)
class ArchTarget:
    """Explicit calibrated Ascend hardware profile for starter generation."""

    sku: str
    npu_arch: str
    aic_count: int
    aiv_count: int
    ub_bytes: int
    l1_bytes: int
    l0c_bytes: int
    has_l0c2ub: bool
    ub_physical_bytes: int = 0
    l2_bytes: int = 0
    hbm_peak_gbps: float = 0.0


# Calibrated against mindie_agent/sim/_data/primitives/{arch35_a5_950dt,arch22_a3_9362,arch22_a3_9382}.json
_ARCH_REGISTRY: dict[str, ArchTarget] = {
    "Ascend950DT_9582": ArchTarget(
        sku="Ascend950DT_9582",
        npu_arch="dav-3510",
        aic_count=32,
        aiv_count=64,
        ub_bytes=248 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=256 * 1024,
        has_l0c2ub=True,
        ub_physical_bytes=256 * 1024,
        l2_bytes=128 * 1024 * 1024,
        hbm_peak_gbps=4000.0,
    ),
    "Ascend910_9382": ArchTarget(
        sku="Ascend910_9382",
        npu_arch="dav-c220",
        aic_count=24,
        aiv_count=48,
        ub_bytes=192 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=128 * 1024,
        has_l0c2ub=False,
        ub_physical_bytes=192 * 1024,
        l2_bytes=192 * 1024 * 1024,
        hbm_peak_gbps=1600.0,
    ),
    "Ascend910_9362": ArchTarget(
        sku="Ascend910_9362",
        npu_arch="dav-c220",
        aic_count=20,
        aiv_count=40,
        ub_bytes=192 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=128 * 1024,
        has_l0c2ub=False,
        ub_physical_bytes=192 * 1024,
        l2_bytes=168 * 1024 * 1024,
        hbm_peak_gbps=1600.0,
    ),
}


def resolve_arch_target(sku: str) -> ArchTarget:
    """Resolve any canonical Ascend SKU or alias via the unified contract registry."""
    try:
        canonical = resolve_scaffold_sku(sku)
    except ValueError as exc:
        supported = ", ".join(sorted(_ARCH_REGISTRY))
        raise ValueError(f"unsupported target SKU {sku!r}; supported canonical SKUs: {supported}") from exc
    return _ARCH_REGISTRY[canonical]


def resolve_motif_kind(motif: MotifKind | str) -> MotifKind:
    """Normalize and validate a motif identifier."""
    if isinstance(motif, MotifKind):
        return motif
    if isinstance(motif, str):
        try:
            return MotifKind(motif)
        except ValueError as exc:
            allowed = ", ".join(m.value for m in SUPPORTED_MOTIFS)
            raise ValueError(f"unsupported motif {motif!r}; supported motifs: {allowed}") from exc
    raise ValueError(f"motif must be MotifKind or str, got {type(motif).__name__}")


@dataclass(frozen=True, slots=True)
class MotifProjectResult:
    """Structured inventory of a generated starter motif project."""

    motif: MotifKind
    sku: str
    npu_arch: str
    out_dir: Path
    entry_symbol: str
    kernel_source: Path
    build_script: Path | None
    bench_script: Path | None
    abi_path: Path | None
    readme_path: Path
    generated_files: tuple[Path, ...]


def _mulan_cpp_header() -> str:
    return (
        "/*\n"
        " * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        " * MindIE is licensed under Mulan PSL v2.\n"
        " * You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
        " * You may obtain a copy of Mulan PSL v2 at:\n"
        " *          http://license.coscl.org.cn/MulanPSL2\n"
        " * THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n"
        " * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
        " * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
        " * See the Mulan PSL v2 for more details.\n"
        " */\n\n"
    )


def _mulan_py_header() -> str:
    return (
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        "# MindIE is licensed under Mulan PSL v2.\n"
        "# You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
        "# You may obtain a copy of Mulan PSL v2 at:\n"
        "#          http://license.coscl.org.cn/MulanPSL2\n"
        "# THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n"
        "# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
        "# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
        "# See the Mulan PSL v2 for more details.\n\n"
    )


def _shared_asc_preamble(arch: ArchTarget) -> str:
    return (
        "#include <stdint.h>\n"
        "#include <c_api/asc_simd.h>\n\n"
        "// ---------------------------------------------------------------------------\n"
        "// 5-Pipe Compile-Time Ablation Hooks (default 0 = all hardware pipes active)\n"
        "// ---------------------------------------------------------------------------\n"
        "#ifndef MINDIE_DROP_PIPE_MTE2\n"
        "#define MINDIE_DROP_PIPE_MTE2 0\n"
        "#endif\n"
        "#ifndef MINDIE_DROP_PIPE_CUBE\n"
        "#define MINDIE_DROP_PIPE_CUBE 0\n"
        "#endif\n"
        "#ifndef MINDIE_DROP_PIPE_FIXPIPE\n"
        "#define MINDIE_DROP_PIPE_FIXPIPE 0\n"
        "#endif\n"
        "#ifndef MINDIE_DROP_PIPE_VEC\n"
        "#define MINDIE_DROP_PIPE_VEC 0\n"
        "#endif\n"
        "#ifndef MINDIE_DROP_PIPE_MTE3\n"
        "#define MINDIE_DROP_PIPE_MTE3 0\n"
        "#endif\n\n"
        "#if MINDIE_DROP_PIPE_MTE2\n"
        "#define MINDIE_IF_PIPE_MTE2(...) do {} while (0)\n"
        "#else\n"
        "#define MINDIE_IF_PIPE_MTE2(...) do { __VA_ARGS__; } while (0)\n"
        "#endif\n"
        "#if MINDIE_DROP_PIPE_CUBE\n"
        "#define MINDIE_IF_PIPE_CUBE(...) do {} while (0)\n"
        "#else\n"
        "#define MINDIE_IF_PIPE_CUBE(...) do { __VA_ARGS__; } while (0)\n"
        "#endif\n"
        "#if MINDIE_DROP_PIPE_FIXPIPE\n"
        "#define MINDIE_IF_PIPE_FIXPIPE(...) do {} while (0)\n"
        "#else\n"
        "#define MINDIE_IF_PIPE_FIXPIPE(...) do { __VA_ARGS__; } while (0)\n"
        "#endif\n"
        "#if MINDIE_DROP_PIPE_VEC\n"
        "#define MINDIE_IF_PIPE_VEC(...) do {} while (0)\n"
        "#else\n"
        "#define MINDIE_IF_PIPE_VEC(...) do { __VA_ARGS__; } while (0)\n"
        "#endif\n"
        "#if MINDIE_DROP_PIPE_MTE3\n"
        "#define MINDIE_IF_PIPE_MTE3(...) do {} while (0)\n"
        "#else\n"
        "#define MINDIE_IF_PIPE_MTE3(...) do { __VA_ARGS__; } while (0)\n"
        "#endif\n\n"
        "// ---------------------------------------------------------------------------\n"
        "// Compile-Time-Gated Per-Lane Hardware Cycle Ring Recorder (0 bytes when disabled)\n"
        "// Capacity is strictly in records per physical lane (24 bytes per CycleRingRecord).\n"
        "// ---------------------------------------------------------------------------\n"
        "#ifndef MINDIE_CYCLE_TIMER_ENABLE\n"
        "#define MINDIE_CYCLE_TIMER_ENABLE 0\n"
        "#endif\n\n"
        "namespace mindie_starter {\n\n"
        f"static constexpr uint64_t kArchUbBytes = {arch.ub_bytes}ULL;\n"
        f"static constexpr uint64_t kArchUbPhysicalBytes = {arch.ub_physical_bytes}ULL;\n"
        f"static constexpr uint64_t kArchL1Bytes = {arch.l1_bytes}ULL;\n"
        f"static constexpr uint64_t kArchL0cBytes = {arch.l0c_bytes}ULL;\n"
        f"static constexpr uint64_t kArchL2Bytes = {arch.l2_bytes}ULL;\n"
        "static constexpr uint32_t kMaxFftsCredits = 2U;  // Double-buffered reuse credits (<= 2, < 15)\n"
        "static constexpr float kNegInfSentinel = -3.402823466e+38F;\n\n"
        "struct alignas(8) CycleRingRecord {\n"
        "    uint64_t start_tick;\n"
        "    uint64_t end_tick;\n"
        "    uint16_t phase_id;\n"
        "    uint16_t kind_id;\n"
        "    uint32_t lane_id;\n"
        "};\n"
        "static_assert(sizeof(CycleRingRecord) == 24U, \"CycleRingRecord ABI size must stay 24 bytes\");\n\n"
        "__aicore__ inline constexpr uint32_t physical_lane_id(\n"
        "    uint32_t core_id,\n"
        "    uint32_t subblock_id,\n"
        "    uint32_t subblocks_per_core\n"
        ") {\n"
        "    return core_id * (subblocks_per_core == 0U ? 1U : subblocks_per_core) + subblock_id;\n"
        "}\n\n"
        "__aicore__ inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {\n"
        "    // Exact overflow-checked 64-bit multiply without triggering 128-bit __multi3 libcalls.\n"
        "    const uint64_t a_hi = a >> 32U;\n"
        "    const uint64_t b_hi = b >> 32U;\n"
        "    if (a_hi != 0ULL && b_hi != 0ULL) {\n"
        "        return false;\n"
        "    }\n"
        "    const uint64_t a_lo = a & 0xFFFFFFFFULL;\n"
        "    const uint64_t b_lo = b & 0xFFFFFFFFULL;\n"
        "    const uint64_t mid = a_hi * b_lo + b_hi * a_lo;\n"
        "    if (mid > 0xFFFFFFFFULL) {\n"
        "        return false;\n"
        "    }\n"
        "    const uint64_t lo_prod = a_lo * b_lo;\n"
        "    const uint64_t mid_shifted = mid << 32U;\n"
        "    if (lo_prod > UINT64_MAX - mid_shifted) {\n"
        "        return false;\n"
        "    }\n"
        "    *out = lo_prod + mid_shifted;\n"
        "    return true;\n"
        "}\n\n"
        "__aicore__ inline bool checked_offset_u64(\n"
        "    uint64_t index,\n"
        "    uint64_t stride_bytes,\n"
        "    uint64_t payload_bytes,\n"
        "    uint64_t alloc_bytes,\n"
        "    uint64_t* out_offset\n"
        ") {\n"
        "    if (out_offset == nullptr || payload_bytes == 0ULL) {\n"
        "        return false;\n"
        "    }\n"
        "    uint64_t start = 0ULL;\n"
        "    if (!checked_mul_u64(index, stride_bytes, &start)) {\n"
        "        return false;\n"
        "    }\n"
        "    if (payload_bytes > alloc_bytes || start > alloc_bytes - payload_bytes) {\n"
        "        return false;\n"
        "    }\n"
        "    *out_offset = start;\n"
        "    return true;\n"
        "}\n\n"
        "__aicore__ inline float approx_log_f32(float x) {\n"
        "    if (x <= 0.0F) {\n"
        "        return kNegInfSentinel;\n"
        "    }\n"
        "    union {\n"
        "        float f;\n"
        "        uint32_t u;\n"
        "    } bits;\n"
        "    bits.f = x;\n"
        "    const int32_t exp2 = static_cast<int32_t>((bits.u >> 23U) & 0xFFU) - 127;\n"
        "    bits.u = (bits.u & 0x007FFFFFU) | 0x3F800000U;\n"
        "    const float m = bits.f;\n"
        "    const float y = (m - 1.0F) / (m + 1.0F);\n"
        "    const float y2 = y * y;\n"
        "    const float ln_m = 2.0F * y *\n"
        "                       (1.0F + y2 * (0.33333334F + y2 * (0.2F + y2 * (0.14285715F + y2 * 0.11111111F))));\n"
        "    return static_cast<float>(exp2) * 0.69314718F + ln_m;\n"
        "}\n\n"
        "struct CycleRecorder {\n"
        "#if MINDIE_CYCLE_TIMER_ENABLE\n"
        "    __gm__ CycleRingRecord* lane_base;\n"
        "    uint32_t records_per_lane;\n"
        "    uint32_t cursor;\n"
        "    uint32_t lane;\n\n"
        "    __aicore__ inline CycleRecorder(\n"
        "        __gm__ uint64_t* ring_words,\n"
        "        uint32_t cap_records_per_lane,\n"
        "        uint32_t core_id,\n"
        "        uint32_t subblock_id = 0U,\n"
        "        uint32_t subblocks_per_core = 1U\n"
        "    )\n"
        "        : lane_base(nullptr),\n"
        "          records_per_lane(cap_records_per_lane),\n"
        "          cursor(0U),\n"
        "          lane(physical_lane_id(core_id, subblock_id, subblocks_per_core)) {\n"
        "        if (ring_words != nullptr && cap_records_per_lane > 0U) {\n"
        "            __gm__ CycleRingRecord* base_rec = reinterpret_cast<__gm__ CycleRingRecord*>(ring_words);\n"
        "            lane_base = base_rec + static_cast<uint64_t>(lane) * static_cast<uint64_t>(cap_records_per_lane);\n"
        "        }\n"
        "    }\n\n"
        "    __aicore__ inline uint64_t begin() const {\n"
        "        return static_cast<uint64_t>(get_sys_cnt());\n"
        "    }\n\n"
        "    __aicore__ inline void emit(uint16_t phase_id, uint16_t kind_id, uint64_t t0) {\n"
        "        if (lane_base == nullptr || cursor >= records_per_lane) {\n"
        "            return;\n"
        "        }\n"
        "        const uint64_t t1 = static_cast<uint64_t>(get_sys_cnt());\n"
        "        __gm__ CycleRingRecord* slot = lane_base + cursor;\n"
        "        slot->start_tick = t0;\n"
        "        slot->end_tick = t1;\n"
        "        slot->phase_id = phase_id;\n"
        "        slot->kind_id = kind_id;\n"
        "        slot->lane_id = lane;\n"
        "        ++cursor;\n"
        "    }\n\n"
        "    __aicore__ inline void flush() const {\n"
        "        if (lane_base != nullptr && cursor > 0U) {\n"
        "            pipe_barrier(PIPE_ALL);\n"
        "            dcci(static_cast<__gm__ void*>(lane_base), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "        }\n"
        "    }\n"
        "#else\n"
        "    __aicore__ inline constexpr CycleRecorder(\n"
        "        __gm__ uint64_t*,\n"
        "        uint32_t,\n"
        "        uint32_t,\n"
        "        uint32_t = 0U,\n"
        "        uint32_t = 1U\n"
        "    ) {}\n"
        "    __aicore__ inline constexpr uint64_t begin() const { return 0ULL; }\n"
        "    __aicore__ inline constexpr void emit(uint16_t, uint16_t, uint64_t) const {}\n"
        "    __aicore__ inline constexpr void flush() const {}\n"
        "#endif\n"
        "};\n\n"
        "}  // namespace mindie_starter\n\n"
    )


def _render_build_sh(arch: ArchTarget, entry_symbol: str) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        "# MindIE is licensed under Mulan PSL v2.\n"
        "set -euo pipefail\n\n"
        "SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
        f"NPU_ARCH=\"${{NPU_ARCH:-{arch.npu_arch}}}\"\n"
        "CYCLE_TIMER=\"${MINDIE_CYCLE_TIMER_ENABLE:-0}\"\n"
        "BUILD_SHARED=\"${BUILD_SHARED:-0}\"\n"
        "if [[ \"${1:-}\" == \"--shared\" ]]; then\n"
        "    BUILD_SHARED=1\n"
        "fi\n\n"
        "EXTRA_DEFS=(\n"
        "    \"-DMINDIE_CYCLE_TIMER_ENABLE=${CYCLE_TIMER}\"\n"
        "    \"-DMINDIE_DROP_PIPE_MTE2=${MINDIE_DROP_PIPE_MTE2:-0}\"\n"
        "    \"-DMINDIE_DROP_PIPE_CUBE=${MINDIE_DROP_PIPE_CUBE:-0}\"\n"
        "    \"-DMINDIE_DROP_PIPE_FIXPIPE=${MINDIE_DROP_PIPE_FIXPIPE:-0}\"\n"
        "    \"-DMINDIE_DROP_PIPE_VEC=${MINDIE_DROP_PIPE_VEC:-0}\"\n"
        "    \"-DMINDIE_DROP_PIPE_MTE3=${MINDIE_DROP_PIPE_MTE3:-0}\"\n"
        ")\n\n"
        "bisheng --npu-arch=\"${NPU_ARCH}\" --cce-aicore-only -std=c++20 -O2 -lineinfo \\\n"
        "    \"${EXTRA_DEFS[@]}\" \\\n"
        "    -c \"${SCRIPT_DIR}/kernel.asc\" -o \"${SCRIPT_DIR}/kernel.o\"\n\n"
        "ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \\\n"
        "    \"${SCRIPT_DIR}/kernel.o\" -o \"${SCRIPT_DIR}/kernel.elf\"\n\n"
        f"echo \"[build.sh] Built Direct-ELF: ${{SCRIPT_DIR}}/kernel.elf (entry={entry_symbol}, arch=${{NPU_ARCH}})\"\n\n"
        "if [[ \"${BUILD_SHARED}\" == \"1\" ]]; then\n"
        "    bisheng --npu-arch=\"${NPU_ARCH}\" -std=c++20 -O2 -lineinfo -fPIC -shared \\\n"
        "        \"${EXTRA_DEFS[@]}\" \\\n"
        "        \"${SCRIPT_DIR}/kernel.asc\" -o \"${SCRIPT_DIR}/libkernel.so\"\n"
        "    echo \"[build.sh] Built Shared Library: ${SCRIPT_DIR}/libkernel.so\"\n"
        "fi\n"
    )


def _mix_1c2v_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("lhs_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("rhs_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("workspace_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("out_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("cycle_ring_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("tile_bytes", FieldKind.UNSIGNED, 40, 8, 8),
            Parameter("num_tiles", FieldKind.UNSIGNED, 48, 4, 4),
            Parameter("ring_capacity", FieldKind.UNSIGNED, 52, 4, 4),
        ),
        size=56,
        alignment=8,
    )


def _render_mix_1c2v_asc(arch: ArchTarget) -> str:
    return (
        _mulan_cpp_header()
        + "/* Clean-room Motif 1: 1C2V MIX GEMM + Vector Epilogue Starter.\n"
        " *\n"
        " * [Invariants]\n"
        " * - Zero global barriers; uses double-buffered local iteration slots (local_step & 1)\n"
        " *   and reverse-credit acquisition BEFORE touching double-buffered slots (credits <= 2).\n"
        " * - Enforces explicit 32B-aligned tile_bytes <= min(kL1SlotBytes, kUbSlotBytes) and\n"
        " *   exact 32B-block partition across AIV subblocks 0/1 (zero OOB even on 32B tiles).\n"
        " * - Deterministic smoke-test operation: AIC writes workspace[i] = lhs[i] + rhs[i],\n"
        " *   AIV computes out[i] = workspace[i] * 2.0F + 1.0F.\n"
        " * - Per-physical-lane cycle ring: AIC -> blk*3+0, AIV0 -> blk*3+1, AIV1 -> blk*3+2.\n"
        " */\n\n"
        + _shared_asc_preamble(arch)
        + "namespace {\n"
        "static constexpr uint32_t kL1SlotBytes = 64U * 1024U;\n"
        "static constexpr uint32_t kUbSlotBytes = 32U * 1024U;\n"
        "static constexpr uint32_t kL0cTileBytes = 64U * 1024U;\n"
        "static_assert(4ULL * kL1SlotBytes <= mindie_starter::kArchL1Bytes, \"L1 ping-pong exceeds budget\");\n"
        "static_assert(2ULL * kUbSlotBytes <= mindie_starter::kArchUbBytes, \"UB ping-pong exceeds budget\");\n"
        "static_assert(kL0cTileBytes <= mindie_starter::kArchL0cBytes, \"L0C tile exceeds budget\");\n"
        "static constexpr int64_t kSyncCubeToVec = 0;\n"
        "static constexpr int64_t kSyncVecToCube = 1;\n"
        "}  // namespace\n\n"
        "#if defined(__DAV_C310_CUBE__) || defined(__DAV_C220_CUBE__) || defined(__DAV_CUBE__)\n"
        "__aicore__ inline void copy_gm2l1_bytes(__cbuf__ void* dst, __gm__ void* src, uint32_t bytes) {\n"
        "#if defined(__DAV_C310__)\n"
        "    asc_copy_gm2l1(dst, src, 1U, bytes, static_cast<uint8_t>(0U), 0ULL, 0U);\n"
        "#else\n"
        "    asc_copy_gm2l1(dst, src, bytes);\n"
        "#endif\n"
        "}\n"
        "#endif\n\n"
        "extern \"C\" __global__ __aicore__ void mix_1c2v_gemm_epilogue_kernel(\n"
        "    __gm__ uint8_t* lhs_gm,\n"
        "    __gm__ uint8_t* rhs_gm,\n"
        "    __gm__ float* workspace_gm,\n"
        "    __gm__ float* out_gm,\n"
        "    __gm__ uint64_t* cycle_ring_gm,\n"
        "    uint64_t tile_bytes,\n"
        "    uint32_t num_tiles,\n"
        "    uint32_t ring_capacity\n"
        ") {\n"
        "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
        "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
        "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
        "    // Explicit 32B-aligned bounded tile contract prevents OOB DMA on all subblocks.\n"
        "    if (blk_num == 0U || num_tiles == 0U || tile_bytes == 0ULL ||\n"
        "        (tile_bytes & 31ULL) != 0ULL || tile_bytes > kUbSlotBytes || tile_bytes > kL1SlotBytes) {\n"
        "        return;\n"
        "    }\n"
        "    const uint32_t copy_bytes = static_cast<uint32_t>(tile_bytes);\n\n"
        "#if defined(__DAV_C310_CUBE__) || defined(__DAV_C220_CUBE__) || defined(__DAV_CUBE__)\n"
        "    mindie_starter::CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 0U, 3U);\n"
        "    dcci(static_cast<__gm__ void*>(lhs_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "    __cbuf__ uint8_t* l1_lhs[2] = {\n"
        "        reinterpret_cast<__cbuf__ uint8_t*>(0ULL),\n"
        "        reinterpret_cast<__cbuf__ uint8_t*>(kL1SlotBytes),\n"
        "    };\n"
        "    __cbuf__ uint8_t* l1_rhs[2] = {\n"
        "        reinterpret_cast<__cbuf__ uint8_t*>(2ULL * kL1SlotBytes),\n"
        "        reinterpret_cast<__cbuf__ uint8_t*>(3ULL * kL1SlotBytes),\n"
        "    };\n"
        "    const uint32_t tile_elems = copy_bytes / static_cast<uint32_t>(sizeof(float));\n"
        "    uint32_t sent = 0U;\n"
        "    uint32_t acked = 0U;\n"
        "    uint32_t local_step = 0U;\n"
        "    for (uint32_t t = blk_idx; t < num_tiles; t += blk_num, ++local_step) {\n"
        "        const uint32_t slot = local_step & 1U;\n"
        "        // Acquire reverse reuse credit BEFORE touching double-buffered L1/workspace slot.\n"
        "        if ((sent - acked) >= mindie_starter::kMaxFftsCredits) {\n"
        "            const uint64_t t_rev = rec.begin();\n"
        "            asc_sync_block_wait(PIPE_MTE2, kSyncVecToCube);\n"
        "            rec.emit(5U, 1U, t_rev);\n"
        "            ++acked;\n"
        "        }\n"
        "        const uint64_t byte_off = static_cast<uint64_t>(t) * tile_bytes;\n"
        "        const uint64_t t_mte2 = rec.begin();\n"
        "        MINDIE_IF_PIPE_MTE2(\n"
        "            copy_gm2l1_bytes(l1_lhs[slot], lhs_gm + byte_off, copy_bytes);\n"
        "            copy_gm2l1_bytes(l1_rhs[slot], rhs_gm + byte_off, copy_bytes);\n"
        "            asc_sync_pipe(PIPE_MTE2)\n"
        "        );\n"
        "        rec.emit(0U, 0U, t_mte2);\n\n"
        "        // Cube MMA hook: plug L1->L0A/L0B MMA accumulation here.\n"
        "        const uint64_t t_cube = rec.begin();\n"
        "        MINDIE_IF_PIPE_CUBE(asc_sync_pipe(PIPE_M));\n"
        "        rec.emit(1U, 0U, t_cube);\n\n"
        "        // Deterministic Fixpipe smoke hook: populate workspace_gm before signaling AIV.\n"
        "        const uint64_t t_fix = rec.begin();\n"
        "        MINDIE_IF_PIPE_FIXPIPE(\n"
        "            __gm__ const float* lhs_f = reinterpret_cast<__gm__ const float*>(lhs_gm + byte_off);\n"
        "            __gm__ const float* rhs_f = reinterpret_cast<__gm__ const float*>(rhs_gm + byte_off);\n"
        "            __gm__ float* ws_f = workspace_gm + (byte_off / sizeof(float));\n"
        "            for (uint32_t i = 0U; i < tile_elems; ++i) {\n"
        "                ws_f[i] = lhs_f[i] + rhs_f[i];\n"
        "            }\n"
        "            pipe_barrier(PIPE_ALL);\n"
        "            dcci(static_cast<__gm__ void*>(ws_f), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "            asc_sync_pipe(PIPE_FIX)\n"
        "        );\n"
        "        rec.emit(2U, 0U, t_fix);\n\n"
        "        asc_sync_block_arrive(PIPE_FIX, kSyncCubeToVec);\n"
        "        ++sent;\n"
        "    }\n"
        "    while (acked < sent) {\n"
        "        asc_sync_block_wait(PIPE_FIX, kSyncVecToCube);\n"
        "        ++acked;\n"
        "    }\n"
        "    rec.flush();\n"
        "#elif defined(__DAV_C310_VEC__) || defined(__DAV_C220_VEC__) || defined(__DAV_VEC__)\n"
        "    const uint32_t sub = static_cast<uint32_t>(get_subblockid());\n"
        "    mindie_starter::CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 1U + (sub & 1U), 3U);\n"
        "    // Exact 32B-block partition: sub0 + sub1 == copy_bytes (sub1 gets 0B on 32B tiles, never OOB).\n"
        "    const uint32_t total_blocks = copy_bytes / 32U;\n"
        "    const uint32_t sub0_blocks = (total_blocks + 1U) / 2U;\n"
        "    const uint32_t sub_bytes = (sub == 0U ? sub0_blocks : (total_blocks - sub0_blocks)) * 32U;\n"
        "    const uint32_t sub_byte_off = sub == 0U ? 0U : (sub0_blocks * 32U);\n"
        "    const uint32_t sub_elems = sub_bytes / static_cast<uint32_t>(sizeof(float));\n"
        "    __ubuf__ float* ub_ping[2] = {\n"
        "        reinterpret_cast<__ubuf__ float*>(0ULL),\n"
        "        reinterpret_cast<__ubuf__ float*>(kUbSlotBytes),\n"
        "    };\n"
        "    uint32_t local_step = 0U;\n"
        "    for (uint32_t t = blk_idx; t < num_tiles; t += blk_num, ++local_step) {\n"
        "        const uint32_t slot = local_step & 1U;\n"
        "        const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;\n"
        "        const uint64_t tile_elem_off = (static_cast<uint64_t>(t) * tile_bytes) / sizeof(float);\n"
        "        const uint64_t sub_elem_off = static_cast<uint64_t>(sub_byte_off) / sizeof(float);\n"
        "        const uint64_t t_wait = rec.begin();\n"
        "        asc_sync_block_wait(PIPE_MTE2, kSyncCubeToVec);\n"
        "        rec.emit(3U, 1U, t_wait);\n\n"
        "        if (sub_bytes > 0U) {\n"
        "            MINDIE_IF_PIPE_MTE2(\n"
        "                asc_copy_gm2ub(ub_ping[slot], workspace_gm + tile_elem_off + sub_elem_off, sub_bytes)\n"
        "            );\n"
        "            asc_sync_notify(PIPE_MTE2, PIPE_S, ev);\n"
        "            asc_sync_wait(PIPE_MTE2, PIPE_S, ev);\n\n"
        "            const uint64_t t_vec = rec.begin();\n"
        "            MINDIE_IF_PIPE_VEC(\n"
        "                for (uint32_t i = 0U; i < sub_elems; ++i) {\n"
        "                    ub_ping[slot][i] = ub_ping[slot][i] * 2.0F + 1.0F;\n"
        "                }\n"
        "                pipe_barrier(PIPE_ALL)\n"
        "            );\n"
        "            rec.emit(4U, 0U, t_vec);\n\n"
        "            asc_sync_notify(PIPE_S, PIPE_MTE3, ev);\n"
        "            asc_sync_wait(PIPE_S, PIPE_MTE3, ev);\n"
        "            MINDIE_IF_PIPE_MTE3(\n"
        "                asc_copy_ub2gm(out_gm + tile_elem_off + sub_elem_off, ub_ping[slot], sub_bytes)\n"
        "            );\n"
        "            asc_sync_pipe(PIPE_MTE3);\n"
        "        }\n"
        "        asc_sync_block_arrive(PIPE_MTE3, kSyncVecToCube);\n"
        "    }\n"
        "    rec.flush();\n"
        "#endif\n"
        "}\n"
    )


def _paged_gather_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("kv_pool_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("page_table_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("out_o_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("out_lse_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("cycle_ring_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("kv_page_stride_bytes", FieldKind.UNSIGNED, 40, 8, 8),
            Parameter("kv_alloc_bytes", FieldKind.UNSIGNED, 48, 8, 8),
            Parameter("num_queries", FieldKind.UNSIGNED, 56, 4, 4),
            Parameter("pages_per_query", FieldKind.UNSIGNED, 60, 4, 4),
            Parameter("page_payload_bytes", FieldKind.UNSIGNED, 64, 4, 4),
            Parameter("emit_partial_lse", FieldKind.UNSIGNED, 68, 4, 4),
            Parameter("ring_capacity", FieldKind.UNSIGNED, 72, 4, 4),
            Parameter("head_dim_elems", FieldKind.UNSIGNED, 76, 4, 4),
        ),
        size=80,
        alignment=8,
    )


def _render_paged_gather_asc(arch: ArchTarget) -> str:
    return (
        _mulan_cpp_header()
        + "/* Clean-room Motif 2: Paged/Strided Gather Attention Starter.\n"
        " *\n"
        " * [Invariants]\n"
        " * - 64-bit byte-offset widening from FIRST operand prevents signed-32 wrap on >2 GiB KV pools.\n"
        " * - Explicit 32B-aligned page_payload_bytes (<= kv_page_stride_bytes) and 32B-aligned\n"
        " *   head_dim_elems * sizeof(float) (multiple of 8 floats) guarantee zero cross-row overwrite.\n"
        " * - Deterministically initializes out_ub before accumulation; emits mean of gathered pages\n"
        " *   and true log-sum-exp (running_max + log(running_sum), or -inf sentinel when all masked).\n"
        " * - Per-physical-lane cycle ring partitioned by blk_idx * ring_capacity records.\n"
        " */\n\n"
        + _shared_asc_preamble(arch)
        + "namespace {\n"
        "static constexpr uint32_t kKvUbSlotBytes = 32U * 1024U;\n"
        "static constexpr uint32_t kOutUbBytes = 16U * 1024U;\n"
        "static constexpr uint32_t kLseUbBytes = 32U;\n"
        "static_assert(2ULL * kKvUbSlotBytes + kOutUbBytes + kLseUbBytes <= mindie_starter::kArchUbBytes,\n"
        "              \"Paged gather UB buffers exceed target capacity\");\n"
        "}  // namespace\n\n"
        "extern \"C\" __global__ __aicore__ void paged_gather_attn_kernel(\n"
        "    __gm__ uint8_t* kv_pool_gm,\n"
        "    __gm__ int32_t* page_table_gm,\n"
        "    __gm__ float* out_o_gm,\n"
        "    __gm__ float* out_lse_gm,\n"
        "    __gm__ uint64_t* cycle_ring_gm,\n"
        "    uint64_t kv_page_stride_bytes,\n"
        "    uint64_t kv_alloc_bytes,\n"
        "    uint32_t num_queries,\n"
        "    uint32_t pages_per_query,\n"
        "    uint32_t page_payload_bytes,\n"
        "    uint32_t emit_partial_lse,\n"
        "    uint32_t ring_capacity,\n"
        "    uint32_t head_dim_elems\n"
        ") {\n"
        "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
        "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
        "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
        "    const uint64_t out_row_bytes_u64 = static_cast<uint64_t>(head_dim_elems) * sizeof(float);\n"
        "    // Enforce explicit 32B-aligned payload & output row contracts (no unpadded row overrun).\n"
        "    if (blk_num == 0U || num_queries == 0U || pages_per_query == 0U ||\n"
        "        page_payload_bytes == 0U || (page_payload_bytes & 31U) != 0U ||\n"
        "        page_payload_bytes > kKvUbSlotBytes ||\n"
        "        static_cast<uint64_t>(page_payload_bytes) > kv_page_stride_bytes ||\n"
        "        head_dim_elems == 0U || (out_row_bytes_u64 & 31ULL) != 0ULL ||\n"
        "        out_row_bytes_u64 > kOutUbBytes) {\n"
        "        return;\n"
        "    }\n"
        "    const uint32_t copy_bytes = page_payload_bytes;\n"
        "    const uint32_t out_bytes = static_cast<uint32_t>(out_row_bytes_u64);\n"
        "    const uint32_t avail_page_elems = copy_bytes / static_cast<uint32_t>(sizeof(float));\n"
        "    const uint32_t active_elems = head_dim_elems < avail_page_elems ? head_dim_elems : avail_page_elems;\n"
        "    dcci(static_cast<__gm__ void*>(page_table_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "    __ubuf__ uint8_t* kv_ub[2] = {\n"
        "        reinterpret_cast<__ubuf__ uint8_t*>(0ULL),\n"
        "        reinterpret_cast<__ubuf__ uint8_t*>(kKvUbSlotBytes),\n"
        "    };\n"
        "    __ubuf__ float* out_ub = reinterpret_cast<__ubuf__ float*>(2ULL * kKvUbSlotBytes);\n"
        "    __ubuf__ float* lse_ub = reinterpret_cast<__ubuf__ float*>(2ULL * kKvUbSlotBytes + kOutUbBytes);\n"
        "    mindie_starter::CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 0U, 1U);\n\n"
        "    for (uint32_t q = blk_idx; q < num_queries; q += blk_num) {\n"
        "        // Deterministically zero-initialize out_ub before accumulating valid pages.\n"
        "        for (uint32_t d = 0U; d < head_dim_elems; ++d) {\n"
        "            out_ub[d] = 0.0F;\n"
        "        }\n"
        "        float running_max = mindie_starter::kNegInfSentinel;\n"
        "        float running_sum = 0.0F;\n"
        "        uint32_t valid_pages = 0U;\n"
        "        const uint64_t table_base = static_cast<uint64_t>(q) * static_cast<uint64_t>(pages_per_query);\n\n"
        "        for (uint32_t p = 0U; p < pages_per_query; ++p) {\n"
        "            const int32_t phys_page = page_table_gm[table_base + p];\n"
        "            if (phys_page < 0) {\n"
        "                continue;\n"
        "            }\n"
        "            uint64_t byte_off = 0ULL;\n"
        "            if (!mindie_starter::checked_offset_u64(\n"
        "                    static_cast<uint64_t>(phys_page),\n"
        "                    kv_page_stride_bytes,\n"
        "                    static_cast<uint64_t>(copy_bytes),\n"
        "                    kv_alloc_bytes,\n"
        "                    &byte_off\n"
        "                )) {\n"
        "                continue;\n"
        "            }\n"
        "            const uint32_t slot = p & 1U;\n"
        "            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;\n"
        "            const uint64_t t_load = rec.begin();\n"
        "            MINDIE_IF_PIPE_MTE2(asc_copy_gm2ub(kv_ub[slot], kv_pool_gm + byte_off, copy_bytes));\n"
        "            rec.emit(0U, 0U, t_load);\n\n"
        "            asc_sync_notify(PIPE_MTE2, PIPE_S, ev);\n"
        "            asc_sync_wait(PIPE_MTE2, PIPE_S, ev);\n\n"
        "            const uint64_t t_vec = rec.begin();\n"
        "            MINDIE_IF_PIPE_VEC(\n"
        "                // Deterministic smoke accumulation (replace with QK^T + online-softmax PV math).\n"
        "                __ubuf__ const float* page_f = reinterpret_cast<__ubuf__ const float*>(kv_ub[slot]);\n"
        "                for (uint32_t d = 0U; d < active_elems; ++d) {\n"
        "                    out_ub[d] += page_f[d];\n"
        "                }\n"
        "                const float block_max = 0.0F;\n"
        "                running_max = valid_pages == 0U ? block_max : (block_max > running_max ? block_max : running_max);\n"
        "                running_sum += 1.0F;\n"
        "                ++valid_pages;\n"
        "                pipe_barrier(PIPE_ALL)\n"
        "            );\n"
        "            rec.emit(1U, 0U, t_vec);\n"
        "        }\n\n"
        "        if (valid_pages > 1U) {\n"
        "            const float inv_count = 1.0F / static_cast<float>(valid_pages);\n"
        "            for (uint32_t d = 0U; d < active_elems; ++d) {\n"
        "                out_ub[d] *= inv_count;\n"
        "            }\n"
        "        }\n"
        "        pipe_barrier(PIPE_ALL);\n"
        "        // Epilogue: store 32B-aligned O_partial (or final O) and true LSE_partial when requested.\n"
        "        const uint64_t out_elem_off = static_cast<uint64_t>(q) * static_cast<uint64_t>(head_dim_elems);\n"
        "        MINDIE_IF_PIPE_MTE3(asc_copy_ub2gm(out_o_gm + out_elem_off, out_ub, out_bytes));\n"
        "        asc_sync_pipe(PIPE_MTE3);\n"
        "        if (emit_partial_lse != 0U && out_lse_gm != nullptr) {\n"
        "            // Use 4-byte MTE3 aligned store to eliminate scalar D-cache false sharing across cores.\n"
        "            lse_ub[0] = running_sum > 0.0F\n"
        "                            ? (running_max + mindie_starter::approx_log_f32(running_sum))\n"
        "                            : mindie_starter::kNegInfSentinel;\n"
        "            pipe_barrier(PIPE_ALL);\n"
        "            MINDIE_IF_PIPE_MTE3(\n"
        "                asc_copy_ub2gm_align(out_lse_gm + q, lse_ub, static_cast<uint32_t>(sizeof(float)))\n"
        "            );\n"
        "            asc_sync_pipe(PIPE_MTE3);\n"
        "        }\n"
        "    }\n"
        "    rec.flush();\n"
        "}\n"
    )


def _stateful_recurrence_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("state_pool_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("token_in_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("token_out_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("slot_ids_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("commit_mask_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("cycle_ring_gm", FieldKind.POINTER, 40, 8, 8),
            Parameter("state_slot_stride_bytes", FieldKind.UNSIGNED, 48, 8, 8),
            Parameter("state_head_stride_bytes", FieldKind.UNSIGNED, 56, 8, 8),
            Parameter("state_alloc_bytes", FieldKind.UNSIGNED, 64, 8, 8),
            Parameter("num_requests", FieldKind.UNSIGNED, 72, 4, 4),
            Parameter("num_heads", FieldKind.UNSIGNED, 76, 4, 4),
            Parameter("tokens_per_req", FieldKind.UNSIGNED, 80, 4, 4),
            Parameter("state_payload_bytes", FieldKind.UNSIGNED, 84, 4, 4),
            Parameter("ring_capacity", FieldKind.UNSIGNED, 88, 4, 4),
            Parameter("decay_scale", FieldKind.FLOAT, 92, 4, 4),
        ),
        size=96,
        alignment=8,
    )


def _render_stateful_recurrence_asc(arch: ArchTarget) -> str:
    return (
        _mulan_cpp_header()
        + "/* Clean-room Motif 3: Request-Owned Stateful Recurrence (GDN/KDA/SSM) Starter.\n"
        " *\n"
        " * [Invariants]\n"
        " * - Exclusive (request, head) ownership per work item (zero cross-core races/barriers).\n"
        " * - 64-bit slot & head byte-offset widening from first operand (>2 GiB pool safe).\n"
        " * - Enforces explicit 32B-aligned state_payload_bytes <= state_head_stride_bytes and\n"
        " *   per-slot/per-head containment so head h can never overwrite head h+1 or slot s+1.\n"
        " * - Deterministic UB-resident smoke recurrence: state = decay_scale * state + token_in,\n"
        " *   with gated state commit (commit_mask[req] == 0 rolls back without writing GM state).\n"
        " * - Per-physical-lane cycle ring partitioned by blk_idx * ring_capacity records.\n"
        " */\n\n"
        + _shared_asc_preamble(arch)
        + "namespace {\n"
        "static constexpr uint32_t kStateUbBytes = 64U * 1024U;\n"
        "static constexpr uint32_t kTokenUbBytes = 16U * 1024U;\n"
        "static_assert(kStateUbBytes + 2ULL * kTokenUbBytes <= mindie_starter::kArchUbBytes,\n"
        "              \"Recurrence UB state + token buffers exceed target capacity\");\n"
        "}  // namespace\n\n"
        "extern \"C\" __global__ __aicore__ void stateful_recurrence_kernel(\n"
        "    __gm__ uint8_t* state_pool_gm,\n"
        "    __gm__ float* token_in_gm,\n"
        "    __gm__ float* token_out_gm,\n"
        "    __gm__ int32_t* slot_ids_gm,\n"
        "    __gm__ uint32_t* commit_mask_gm,\n"
        "    __gm__ uint64_t* cycle_ring_gm,\n"
        "    uint64_t state_slot_stride_bytes,\n"
        "    uint64_t state_head_stride_bytes,\n"
        "    uint64_t state_alloc_bytes,\n"
        "    uint32_t num_requests,\n"
        "    uint32_t num_heads,\n"
        "    uint32_t tokens_per_req,\n"
        "    uint32_t state_payload_bytes,\n"
        "    uint32_t ring_capacity,\n"
        "    float decay_scale\n"
        ") {\n"
        "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
        "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
        "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
        "    const uint64_t total_items = static_cast<uint64_t>(num_requests) * static_cast<uint64_t>(num_heads);\n"
        "    uint64_t heads_span_bytes = 0ULL;\n"
        "    // Enforce 32B-aligned payload and strict per-head/per-slot bounds.\n"
        "    if (blk_num == 0U || total_items == 0ULL || tokens_per_req == 0U ||\n"
        "        state_payload_bytes == 0U || (state_payload_bytes & 31U) != 0U ||\n"
        "        state_payload_bytes > kStateUbBytes ||\n"
        "        static_cast<uint64_t>(state_payload_bytes) > state_head_stride_bytes ||\n"
        "        !mindie_starter::checked_mul_u64(\n"
        "            static_cast<uint64_t>(num_heads), state_head_stride_bytes, &heads_span_bytes\n"
        "        ) ||\n"
        "        heads_span_bytes > state_slot_stride_bytes) {\n"
        "        return;\n"
        "    }\n"
        "    const uint32_t state_bytes = state_payload_bytes;\n"
        "    const uint32_t tok_bytes = state_bytes < kTokenUbBytes ? state_bytes : kTokenUbBytes;\n"
        "    dcci(static_cast<__gm__ void*>(slot_ids_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "    __ubuf__ uint8_t* state_ub = reinterpret_cast<__ubuf__ uint8_t*>(0ULL);\n"
        "    __ubuf__ float* state_f = reinterpret_cast<__ubuf__ float*>(state_ub);\n"
        "    __ubuf__ float* tok_ub[2] = {\n"
        "        reinterpret_cast<__ubuf__ float*>(kStateUbBytes),\n"
        "        reinterpret_cast<__ubuf__ float*>(kStateUbBytes + kTokenUbBytes),\n"
        "    };\n"
        "    mindie_starter::CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 0U, 1U);\n\n"
        "    for (uint64_t item = blk_idx; item < total_items; item += blk_num) {\n"
        "        const uint32_t req_idx = static_cast<uint32_t>(item / num_heads);\n"
        "        const uint32_t head_idx = static_cast<uint32_t>(item % num_heads);\n"
        "        const int32_t slot_id = slot_ids_gm[req_idx];\n"
        "        if (slot_id < 0) {\n"
        "            continue;\n"
        "        }\n"
        "        // 64-bit slot containment inside state_alloc_bytes and head containment inside slot.\n"
        "        uint64_t slot_base = 0ULL;\n"
        "        uint64_t head_rel = 0ULL;\n"
        "        if (!mindie_starter::checked_offset_u64(\n"
        "                static_cast<uint64_t>(slot_id),\n"
        "                state_slot_stride_bytes,\n"
        "                state_slot_stride_bytes,\n"
        "                state_alloc_bytes,\n"
        "                &slot_base\n"
        "            )) {\n"
        "            continue;\n"
        "        }\n"
        "        if (!mindie_starter::checked_offset_u64(\n"
        "                static_cast<uint64_t>(head_idx),\n"
        "                state_head_stride_bytes,\n"
        "                static_cast<uint64_t>(state_bytes),\n"
        "                state_slot_stride_bytes,\n"
        "                &head_rel\n"
        "            )) {\n"
        "            continue;\n"
        "        }\n"
        "        const uint64_t state_byte_off = slot_base + head_rel;\n\n"
        "        // Load request-owned (req, head) state ONCE into UB.\n"
        "        const uint64_t t_load = rec.begin();\n"
        "        MINDIE_IF_PIPE_MTE2(asc_copy_gm2ub(state_ub, state_pool_gm + state_byte_off, state_bytes));\n"
        "        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);\n"
        "        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);\n"
        "        rec.emit(0U, 0U, t_load);\n\n"
        "        // Multi-token MTP recurrence step keeping state resident in UB.\n"
        "        const uint32_t tok_elems = tok_bytes / static_cast<uint32_t>(sizeof(float));\n"
        "        for (uint32_t step = 0U; step < tokens_per_req; ++step) {\n"
        "            const uint32_t ping = step & 1U;\n"
        "            const event_t ev = ping ? EVENT_ID1 : EVENT_ID0;\n"
        "            const uint64_t tok_off =\n"
        "                (item * static_cast<uint64_t>(tokens_per_req) + step) * static_cast<uint64_t>(tok_elems);\n"
        "            MINDIE_IF_PIPE_MTE2(asc_copy_gm2ub(tok_ub[ping], token_in_gm + tok_off, tok_bytes));\n"
        "            asc_sync_notify(PIPE_MTE2, PIPE_S, ev);\n"
        "            asc_sync_wait(PIPE_MTE2, PIPE_S, ev);\n\n"
        "            const uint64_t t_vec = rec.begin();\n"
        "            MINDIE_IF_PIPE_VEC(\n"
        "                for (uint32_t i = 0U; i < tok_elems; ++i) {\n"
        "                    const float updated = decay_scale * state_f[i] + tok_ub[ping][i];\n"
        "                    state_f[i] = updated;\n"
        "                    tok_ub[ping][i] = updated;\n"
        "                }\n"
        "                pipe_barrier(PIPE_ALL)\n"
        "            );\n"
        "            rec.emit(1U, 0U, t_vec);\n\n"
        "            asc_sync_notify(PIPE_S, PIPE_MTE3, ev);\n"
        "            asc_sync_wait(PIPE_S, PIPE_MTE3, ev);\n"
        "            MINDIE_IF_PIPE_MTE3(asc_copy_ub2gm(token_out_gm + tok_off, tok_ub[ping], tok_bytes));\n"
        "            asc_sync_pipe(PIPE_MTE3);\n"
        "        }\n\n"
        "        // Single commit gated by MTP speculative accept/rollback mask (0 = rollback -> no write).\n"
        "        const bool should_commit = (commit_mask_gm == nullptr) || (commit_mask_gm[req_idx] != 0U);\n"
        "        if (should_commit) {\n"
        "            const uint64_t t_commit = rec.begin();\n"
        "            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);\n"
        "            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);\n"
        "            MINDIE_IF_PIPE_MTE3(\n"
        "                asc_copy_ub2gm(state_pool_gm + state_byte_off, state_ub, state_bytes)\n"
        "            );\n"
        "            asc_sync_pipe(PIPE_MTE3);\n"
        "            rec.emit(2U, 0U, t_commit);\n"
        "        }\n"
        "    }\n"
        "    rec.flush();\n"
        "}\n"
    )


def _render_triton_kernel_py() -> str:
    return (
        _mulan_py_header()
        + '"""Clean-room Motif 4: Triton-Ascend Fused RMSNorm + SiLU Vector Starter.\n'
        "\n"
        "[Invariants]\n"
        "- Safe UB tile sizing: BLOCK_SIZE <= 4096 (prevents BiShengIR cbuf overflow).\n"
        "- Zero global barriers: each program owns an independent row.\n"
        "- Validates contiguous unit inner stride on output before unit-stride stores.\n"
        "- Arbitrary hidden width supported via chunked UB loops.\n"
        "- NPUGraph / ACLGraph capture safe.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "import torch\n"
        "import torch_npu  # noqa: F401\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        f"MAX_SAFE_BLOCK_SIZE = {MAX_TRITON_SAFE_BLOCK_SIZE}\n"
        "DEFAULT_BLOCK_SIZE = 1024\n\n\n"
        "@triton.jit\n"
        "def fused_rmsnorm_silu_kernel(\n"
        "    x_ptr,\n"
        "    w_ptr,\n"
        "    y_ptr,\n"
        "    stride_x,\n"
        "    stride_y,\n"
        "    n_cols,\n"
        "    eps,\n"
        "    BLOCK_SIZE: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    x_row = x_ptr + row * stride_x\n"
        "    y_row = y_ptr + row * stride_y\n\n"
        "    sq_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)\n"
        "    for col_start in range(0, n_cols, BLOCK_SIZE):\n"
        "        offs = col_start + tl.arange(0, BLOCK_SIZE)\n"
        "        mask = offs < n_cols\n"
        "        xv = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "        sq_acc += xv * xv\n"
        "    mean_sq = tl.sum(sq_acc, axis=0) / n_cols\n"
        "    rstd = tl.rsqrt(mean_sq + eps)\n\n"
        "    for col_start in range(0, n_cols, BLOCK_SIZE):\n"
        "        offs = col_start + tl.arange(0, BLOCK_SIZE)\n"
        "        mask = offs < n_cols\n"
        "        xv = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "        wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "        normed = xv * rstd * wv\n"
        "        out = normed * tl.sigmoid(normed)\n"
        "        tl.store(y_row + offs, out.to(x_ptr.dtype.element_ty), mask=mask)\n\n\n"
        "def validate_block_size(block_size: int) -> int:\n"
        "    if type(block_size) is not int or block_size < 64 or block_size > MAX_SAFE_BLOCK_SIZE:\n"
        "        raise ValueError(\n"
        "            f'BLOCK_SIZE={block_size} violates safe UB bound [64, {MAX_SAFE_BLOCK_SIZE}] '\n"
        "            '(prevents BiShengIR cbuf overflow)'\n"
        "        )\n"
        "    if block_size & (block_size - 1) != 0:\n"
        "        raise ValueError(f'BLOCK_SIZE must be a power of two, got {block_size}')\n"
        "    return block_size\n\n\n"
        "def fused_rmsnorm_silu(\n"
        "    x: torch.Tensor,\n"
        "    weight: torch.Tensor,\n"
        "    *,\n"
        "    eps: float = 1e-6,\n"
        "    block_size: int = DEFAULT_BLOCK_SIZE,\n"
        "    out: torch.Tensor | None = None,\n"
        ") -> torch.Tensor:\n"
        "    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.shape[0]:\n"
        "        raise ValueError(f'expected x:(M,D) and weight:(D,), got {tuple(x.shape)} and {tuple(weight.shape)}')\n"
        "    if not x.is_contiguous() or not weight.is_contiguous():\n"
        "        raise ValueError('inputs must be contiguous tensors')\n"
        "    bs = validate_block_size(block_size)\n"
        "    n_rows, n_cols = x.shape\n"
        "    y = torch.empty_like(x) if out is None else out\n"
        "    if y.shape != x.shape or y.dtype != x.dtype or y.device != x.device:\n"
        "        raise ValueError('out tensor must match x shape, dtype, and device')\n"
        "    if y.stride(-1) != 1 or (n_rows > 1 and y.stride(0) < n_cols):\n"
        "        raise ValueError(\n"
        "            f'out tensor must have contiguous inner stride 1 and non-overlapping rows, got stride={tuple(y.stride())}'\n"
        "        )\n"
        "    fused_rmsnorm_silu_kernel[(n_rows,)](\n"
        "        x, weight, y, x.stride(0), y.stride(0), n_cols, float(eps), BLOCK_SIZE=bs\n"
        "    )\n"
        "    return y\n"
    )


def _render_triton_bench_py(arch: ArchTarget) -> str:
    return (
        _mulan_py_header()
        + '"""Live Ascend NPU parity, NPUGraph replay, and AB/BA universal benchmark for Triton-Ascend starter.\n'
        "\n"
        "Emits a canonical `mindie-universal-bench/1` receipt directly consumable by\n"
        "`mindie-agent kernel verify --universal-bench <receipt.json>`.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import hashlib\n"
        "import json\n"
        "import math\n"
        "from pathlib import Path\n\n"
        "import torch\n"
        "import torch_npu  # noqa: F401\n\n"
        "from kernel import DEFAULT_BLOCK_SIZE, fused_rmsnorm_silu\n"
        "from mindie_agent.kernel.target_kit.direct_elf_harness import run_universal_abba_bench\n\n"
        f"TARGET_SKU = {arch.sku!r}\n"
        f"TARGET_HBM_PEAK_GBPS = {arch.hbm_peak_gbps!r}\n"
        f"TARGET_L2_BYTES = {arch.l2_bytes!r}\n"
        "_DTYPES = {\n"
        "    'bf16': (torch.bfloat16, 2.5e-2, 5e-3),\n"
        "    'fp16': (torch.float16, 1.0e-2, 2e-3),\n"
        "    'fp32': (torch.float32, 1.0e-4, 1e-4),\n"
        "}\n\n\n"
        "def reference_rmsnorm_silu(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:\n"
        "    x32 = x.float()\n"
        "    w32 = weight.float()\n"
        "    rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)\n"
        "    normed = x32 * rstd * w32\n"
        "    return (normed * torch.sigmoid(normed)).to(x.dtype)\n\n\n"
        "def _check_finite_error(label: str, err: float | None, tol: float) -> None:\n"
        "    if err is None or not math.isfinite(err) or err > tol:\n"
        "        raise RuntimeError(f'{label} failed: err={err} (tol={tol})')\n\n\n"
        "def run_benchmark(\n"
        "    rows: int,\n"
        "    cols: int,\n"
        "    dtype_name: str,\n"
        "    block_size: int,\n"
        "    eps: float,\n"
        "    warmup: int,\n"
        "    iters: int,\n"
        "    *,\n"
        "    blocks: int = 6,\n"
        "    cold_l2: bool = True,\n"
        ") -> dict[str, object]:\n"
        "    if dtype_name not in _DTYPES:\n"
        "        raise ValueError(f'unsupported dtype {dtype_name!r}; choose from {sorted(_DTYPES)}')\n"
        "    dtype, max_abs_tol, rel_l2_tol = _DTYPES[dtype_name]\n"
        "    torch.npu.set_device(0)\n"
        "    torch.manual_seed(0)\n\n"
        "    def _setup_inputs() -> dict[str, torch.Tensor]:\n"
        "        x = torch.randn((rows, cols), device='npu', dtype=dtype)\n"
        "        weight = torch.randn((cols,), device='npu', dtype=dtype)\n"
        "        out = torch.empty_like(x)\n"
        "        return {'x': x, 'weight': weight, 'out': out}\n\n"
        "    def _baseline(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:\n"
        "        out.copy_(reference_rmsnorm_silu(x, weight, eps))\n"
        "        return out\n\n"
        "    def _candidate(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:\n"
        "        return fused_rmsnorm_silu(x, weight, eps=eps, block_size=block_size, out=out)\n\n"
        "    elem_bytes = torch.empty((), dtype=dtype).element_size()\n"
        "    # Compulsory HBM bytes: read x + read weight + write out.\n"
        "    compulsory_hbm_bytes = (2 * rows * cols + cols) * elem_bytes\n\n"
        "    receipt = run_universal_abba_bench(\n"
        "        baseline_fn=_baseline,\n"
        "        candidate_fn=_candidate,\n"
        "        setup_inputs_fn=_setup_inputs,\n"
        "        compulsory_hbm_bytes=compulsory_hbm_bytes,\n"
        "        blocks=blocks,\n"
        "        replays_per_block=iters,\n"
        "        use_npu_graph=True,\n"
        "        cold_l2=cold_l2,\n"
        "        poison_outputs=True,\n"
        "        check_parity=True,\n"
        "        rel_l2_tol=rel_l2_tol,\n"
        "        cosine_tol=0.999,\n"
        "        max_abs_tol=max_abs_tol,\n"
        "        hbm_peak_gbps=TARGET_HBM_PEAK_GBPS,\n"
        "        l2_bytes=TARGET_L2_BYTES,\n"
        "        warmup_iters=warmup,\n"
        "        name='fused_rmsnorm_silu',\n"
        "        backend='triton',\n"
        "        region='triton_vector_fusion',\n"
        "    )\n"
        "    # Reject NaN/Inf and out-of-tolerance errors explicitly.\n"
        "    _check_finite_error('eager max_abs parity', receipt.max_abs, max_abs_tol)\n"
        "    _check_finite_error('eager rel_l2 parity', receipt.rel_l2, rel_l2_tol)\n"
        "    _check_finite_error('NPUGraph eager_vs_graph parity', receipt.eager_vs_graph_max_abs, max_abs_tol)\n"
        "    if receipt.nan_or_inf_count > 0 or not receipt.passed:\n"
        "        raise RuntimeError(\n"
        "            f'universal benchmark failed (nonfinite={receipt.nan_or_inf_count}): {receipt.failure_reasons}'\n"
        "        )\n"
        "    summary = receipt.to_dict()\n"
        "    kernel_file = Path(__file__).resolve().with_name('kernel.py')\n"
        "    if kernel_file.is_file():\n"
        "        summary['source_sha256'] = hashlib.sha256(kernel_file.read_bytes()).hexdigest()\n"
        "    return summary\n\n\n"
        "def main() -> None:\n"
        "    parser = argparse.ArgumentParser(description=__doc__)\n"
        "    parser.add_argument('--rows', type=int, default=64)\n"
        "    parser.add_argument('--cols', type=int, default=4096)\n"
        "    parser.add_argument('--dtype', choices=sorted(_DTYPES), default='bf16')\n"
        "    parser.add_argument('--block-size', type=int, default=DEFAULT_BLOCK_SIZE)\n"
        "    parser.add_argument('--eps', type=float, default=1e-6)\n"
        "    parser.add_argument('--warmup', type=int, default=5)\n"
        "    parser.add_argument('--iters', type=int, default=20)\n"
        "    parser.add_argument('--blocks', type=int, default=6)\n"
        "    parser.add_argument('--no-cold-l2', action='store_true')\n"
        "    parser.add_argument('--json-out', type=Path, default=None)\n"
        "    args = parser.parse_args()\n"
        "    summary = run_benchmark(\n"
        "        args.rows,\n"
        "        args.cols,\n"
        "        args.dtype,\n"
        "        args.block_size,\n"
        "        args.eps,\n"
        "        args.warmup,\n"
        "        args.iters,\n"
        "        blocks=args.blocks,\n"
        "        cold_l2=not args.no_cold_l2,\n"
        "    )\n"
        "    payload = json.dumps(summary, indent=2, sort_keys=True)\n"
        "    print(payload)\n"
        "    if args.json_out is not None:\n"
        "        args.json_out.parent.mkdir(parents=True, exist_ok=True)\n"
        "        args.json_out.write_text(payload + '\\n', encoding='utf-8')\n\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _render_readme(motif: MotifKind, arch: ArchTarget, entry_symbol: str) -> str:
    if motif is MotifKind.TRITON_VECTOR_FUSION:
        return (
            f"# {motif.value} ({arch.sku} / {arch.npu_arch})\n\n"
            "Clean-room Tier-2 Triton-Ascend vector fusion starter (`fused_rmsnorm_silu_kernel`).\n\n"
            "## Guardrails\n"
            f"- Safe UB tile bound: `BLOCK_SIZE <= {MAX_TRITON_SAFE_BLOCK_SIZE}` prevents BiShengIR `cbuf overflow`.\n"
            "- Validates contiguous unit inner stride on output before Triton stores.\n"
            "- Zero global barriers: each program independently owns one row.\n"
            "- Runs `run_universal_abba_bench` (NaN/Inf rejection, poison check, `torch.npu.NPUGraph` replay) and\n"
            "  emits a canonical `mindie-universal-bench/1` receipt for `mindie-agent kernel verify --universal-bench`.\n\n"
            "## Quick Run\n"
            "```bash\n"
            "python3 bench.py --rows 64 --cols 4096 --dtype bf16 --block-size 1024 --json-out receipt.json\n"
            "mindie-agent kernel verify --universal-bench receipt.json --json\n"
            "```\n"
        )
    return (
        f"# {motif.value} ({arch.sku} / {arch.npu_arch})\n\n"
        f"Clean-room Tier-1 Direct-ELF Ascend C++20 starter (`{entry_symbol}`).\n\n"
        "## Guardrails\n"
        "- Generated at runtime outside git to preserve 100% CANN license firewall compliance.\n"
        "- Calibrated SRAM budgets: usable UB = "
        f"{arch.ub_bytes // 1024} KiB (physical {arch.ub_physical_bytes // 1024} KiB), "
        f"L1 = {arch.l1_bytes // 1024} KiB, L0C = {arch.l0c_bytes // 1024} KiB, L2 = {arch.l2_bytes // (1024 * 1024)} MiB.\n"
        "- Enforces explicit 32B-aligned DMA contracts and deterministic initialized smoke outputs.\n"
        "- Built-in 5-pipe ablation hooks (`MINDIE_DROP_PIPE_MTE2|CUBE|FIXPIPE|VEC|MTE3=1`).\n"
        "- Per-physical-lane hardware cycle ring (`MINDIE_CYCLE_TIMER_ENABLE=1`; capacity in records per lane).\n"
        "- `abi.json` matches `mindie_agent.contracts.kernel.ParameterABI` for Direct-ELF validation.\n\n"
        "## Quick Build\n"
        "```bash\n"
        "./build.sh            # Direct-ELF kernel.elf\n"
        "./build.sh --shared   # Direct-ELF kernel.elf + optional libkernel.so\n"
        "```\n"
    )


def _is_safe_managed_filename(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in {".", ".."}
        and Path(name).name == name
        and "/" not in name
        and "\\" not in name
    )


def _read_owned_motif_manifest(directory: Path) -> tuple[str, ...]:
    """Validate and return managed filenames from an existing toolkit ownership marker."""
    marker = directory / MOTIF_MANIFEST_FILENAME
    if marker.is_symlink() or not marker.is_file():
        raise ValueError(
            f"refusing --force overwrite of non-empty directory without toolkit ownership marker "
            f"({MOTIF_MANIFEST_FILENAME}): {directory}"
        )
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(
            f"refusing --force overwrite: unreadable toolkit ownership marker {marker}: {exc}"
        ) from exc
    if not isinstance(raw, dict) or raw.get("schema") != MOTIF_MANIFEST_SCHEMA:
        raise ValueError(
            f"refusing --force overwrite: invalid toolkit ownership marker schema in {marker}"
        )
    managed = raw.get("managed_files")
    if not isinstance(managed, list) or not managed or not all(_is_safe_managed_filename(item) for item in managed):
        raise ValueError(
            f"refusing --force overwrite: invalid managed_files in toolkit ownership marker {marker}"
        )
    return tuple(str(item) for item in managed)


def _publish_staged_project(
    resolved_out: Path,
    staged_payloads: dict[str, tuple[bytes, int | None]],
    *,
    previous_managed: tuple[str, ...],
) -> None:
    """Stage all generated files in a private sibling directory and publish without rmtree."""
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".mindie-motif-stage-") as stage_str:
        stage_dir = Path(stage_str)
        for name, (content, mode) in staged_payloads.items():
            staged_file = stage_dir / name
            staged_file.write_bytes(content)
            if mode is not None:
                os.chmod(staged_file, mode)

        if not resolved_out.exists():
            os.chmod(stage_dir, 0o755)
            stage_dir.rename(resolved_out)
            return

        new_names = set(staged_payloads)
        stale_names = tuple(name for name in previous_managed if name not in new_names)
        for name in (*staged_payloads, *stale_names):
            dest = resolved_out / name
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError(f"refusing to replace non-regular or symlink path inside motif dir: {dest}")

        for name in staged_payloads:
            os.replace(stage_dir / name, resolved_out / name)
        for name in stale_names:
            (resolved_out / name).unlink(missing_ok=True)


def generate_motif_project(
    motif: MotifKind | str,
    out_dir: Path,
    *,
    sku: str = "Ascend950DT_9582",
    force: bool = False,
) -> MotifProjectResult:
    """Generate a clean-room, 10-second-compilable starter project into out_dir."""
    if not isinstance(out_dir, Path):
        raise ValueError("out_dir must be a pathlib.Path instance")
    if out_dir.is_symlink():
        raise ValueError(f"motif output path must not be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"motif output path exists and is not a directory: {out_dir}")

    kind = resolve_motif_kind(motif)
    arch = resolve_arch_target(sku)
    resolved_out = out_dir.resolve()
    if resolved_out == resolved_out.parent:
        raise ValueError(f"refusing to write motif project to filesystem root: {resolved_out}")

    previous_managed: tuple[str, ...] = ()
    if resolved_out.exists() and any(resolved_out.iterdir()):
        if not force:
            raise FileExistsError(
                f"motif output directory already exists and is non-empty: {resolved_out} "
                "(pass force=True to overwrite)"
            )
        previous_managed = _read_owned_motif_manifest(resolved_out)

    staged_payloads: dict[str, tuple[bytes, int | None]] = {}
    if kind is MotifKind.TRITON_VECTOR_FUSION:
        entry_symbol = "fused_rmsnorm_silu_kernel"
        staged_payloads["kernel.py"] = (_render_triton_kernel_py().encode("utf-8"), None)
        staged_payloads["bench.py"] = (_render_triton_bench_py(arch).encode("utf-8"), None)
        staged_payloads["README.md"] = (_render_readme(kind, arch, entry_symbol).encode("utf-8"), None)
        kernel_path = resolved_out / "kernel.py"
        build_path: Path | None = None
        bench_path: Path | None = resolved_out / "bench.py"
        abi_path: Path | None = None
        readme_path = resolved_out / "README.md"
    else:
        if kind is MotifKind.MIX_1C2V_GEMM_EPILOGUE:
            entry_symbol = "mix_1c2v_gemm_epilogue_kernel"
            asc_src = _render_mix_1c2v_asc(arch)
            abi = _mix_1c2v_abi()
        elif kind is MotifKind.PAGED_GATHER_ATTN:
            entry_symbol = "paged_gather_attn_kernel"
            asc_src = _render_paged_gather_asc(arch)
            abi = _paged_gather_abi()
        elif kind is MotifKind.STATEFUL_RECURRENCE:
            entry_symbol = "stateful_recurrence_kernel"
            asc_src = _render_stateful_recurrence_asc(arch)
            abi = _stateful_recurrence_abi()
        else:
            raise ValueError(f"unhandled motif kind: {kind}")

        staged_payloads["kernel.asc"] = (asc_src.encode("utf-8"), None)
        staged_payloads["build.sh"] = (_render_build_sh(arch, entry_symbol).encode("utf-8"), 0o755)
        staged_payloads["abi.json"] = (KERNEL_CODEC.dumps(abi), None)
        staged_payloads["README.md"] = (_render_readme(kind, arch, entry_symbol).encode("utf-8"), None)
        kernel_path = resolved_out / "kernel.asc"
        build_path = resolved_out / "build.sh"
        bench_path = None
        abi_path = resolved_out / "abi.json"
        readme_path = resolved_out / "README.md"

    managed_files = sorted((*staged_payloads, MOTIF_MANIFEST_FILENAME))
    manifest_doc = {
        "schema": MOTIF_MANIFEST_SCHEMA,
        "motif": kind.value,
        "sku": arch.sku,
        "npu_arch": arch.npu_arch,
        "entry_symbol": entry_symbol,
        "managed_files": managed_files,
    }
    staged_payloads[MOTIF_MANIFEST_FILENAME] = (
        (json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        None,
    )

    _publish_staged_project(resolved_out, staged_payloads, previous_managed=previous_managed)
    generated = tuple(resolved_out / name for name in managed_files)

    return MotifProjectResult(
        motif=kind,
        sku=arch.sku,
        npu_arch=arch.npu_arch,
        out_dir=resolved_out,
        entry_symbol=entry_symbol,
        kernel_source=kernel_path,
        build_script=build_path,
        bench_script=bench_path,
        abi_path=abi_path,
        readme_path=readme_path,
        generated_files=generated,
    )


__all__ = (
    "MAX_TRITON_SAFE_BLOCK_SIZE",
    "MOTIF_MANIFEST_FILENAME",
    "MOTIF_MANIFEST_SCHEMA",
    "SUPPORTED_MOTIFS",
    "ArchTarget",
    "MotifKind",
    "MotifProjectResult",
    "generate_motif_project",
    "resolve_arch_target",
    "resolve_motif_kind",
)
