# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project sealed Ascend primitives into the TileLang lowering API."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.sim.schema.common import ModelingError

from .loader import default_primitives_dir, load_primitives
from .schema import PrimitiveTable, compute_envelope_sha256, parse_primitive_table

TILELANG_CALIBRATION_SCHEMA_VERSION = "mindie-l0-primitives/1"
TILELANG_DEFAULT_ARCH_PRESET = "npu_arch_3510"
TILELANG_SEALED_FILES: Mapping[str, str] = MappingProxyType({
    "npu_arch_3510": "arch35_a5_950dt.json",
})
TILELANG_ARCH_ALIASES: Mapping[str, str] = MappingProxyType({
    "npu_arch_3510": "npu_arch_3510",
    "arch35": "npu_arch_3510",
    "dav_3510": "npu_arch_3510",
    "dav-3510": "npu_arch_3510",
    "ascend950dt_9582": "npu_arch_3510",
    "ascend950dt_9581": "npu_arch_3510",
})
TILELANG_SEALED_ENVELOPE_SHA256: Mapping[str, str] = MappingProxyType({
    "npu_arch_3510": "ca661bc524cd078e007a3521569f84fe289d429958e315632908ca6067a032ff",
})

TILELANG_DMA_STAGE_SINGLE = 1
TILELANG_DMA_STAGE_DOUBLE = 2
TILELANG_DMA_STAGE_TRIPLE = 3
TILELANG_CALIBRATION_CACHE_SIZE = 8
TILELANG_OPS_PER_GOP = 1_000_000_000.0
TILELANG_BYTES_PER_KIB = 1024.0
TILELANG_ACL_UB_OVERFLOW_CODE = "ACL 107000"

_FP8_E4M3_DTYPE_NAMES = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn"})
_MXFP8_DTYPE_NAMES = frozenset({"mxfp8", "mxfp8_e4m3", "paired_e8m0"})
_FP32_DTYPE_NAMES = frozenset({"fp32", "float32"})
_BF16_DTYPE_NAMES = frozenset({"bf16", "bfloat16"})
_VALID_CUBE_EPILOGUES = frozenset({"fixpipe", "dual_copy", "atomic_add"})


def compute_tilelang_envelope_sha256(payload: Mapping[str, Any]) -> str:
    """Return canonical SHA-256 digest of a TileLang calibration envelope."""
    return compute_envelope_sha256(payload)

def _canonical_arch_preset(arch_preset: str) -> str:
    key = str(arch_preset or "").strip().lower()
    resolved = TILELANG_ARCH_ALIASES.get(key)
    if resolved is None:
        raise ModelingError(f"tilelang_calibration_arch_unsupported:{arch_preset}")
    return resolved


@dataclass(frozen=True, slots=True)
class TileLangCalibration:
    """Immutable silicon-calibrated TileLang-Ascend multi-level API envelope."""

    schema_version: str
    arch_preset: str
    observed_silicon: str
    tilelang_version: str
    bisheng_target: str
    envelope_sha256: str
    ascendc_l0_envelope_sha256: str
    total_ub_per_aiv: int
    simd_usable_ub_bytes: int
    simt_usable_ub_bytes: int
    simt_recommended_user_ub_bytes: int
    empirical_simt_launch_fail_dyn_ubuf_bytes: int
    aclgraph_supported: bool
    aclgraph_issue_us: float
    eager_tvm_ffi_prealloc_us: float
    eager_tvm_ffi_callee_alloc_us: float
    jit_compile_ms: float | None
    v_mte3_set_wait_pair_ns: float
    simt_reg_fma_gops_per_aiv: float
    simt_reg_exp_gops_per_aiv: float
    simt_ub_fma_gops_per_aiv: float
    simt_ub_exp_gops_per_aiv: float
    simt_reducer_sum_gops_per_aiv: float
    simd_reg_alu_gops_per_aiv: float
    simd_ub_stream_vadd_gops_per_aiv: float
    simd_sfu_exp_gops_per_aiv: float
    simd_vcvt_bf16_gbps_per_aiv: float
    ascendc_l0_reference_p50: Mapping[str, float]

    @property
    def eta_copy_rw11_stages1(self) -> float:
        return self.dma_attainment(1)

    @property
    def eta_copy_rw11_stages2(self) -> float:
        return self.dma_attainment(2)

    @property
    def eta_copy_rw11_stages3(self) -> float:
        return self.dma_attainment(3)

    @property
    def eta_copy_rw21_simt(self) -> float:
        return self.dma_attainment(uses_simt=True, rw_pattern="rw21")

    @property
    def eta_copy_rw21_simd(self) -> float:
        return self.dma_attainment(uses_simt=False, rw_pattern="rw21")

    @property
    def eta_cube_bf16_fixpipe(self) -> float:
        return 1.0

    @property
    def eta_cube_bf16_dualcopy_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_bf16_atomic_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_fp8_fixpipe(self) -> float:
        return 1.0

    @property
    def eta_cube_fp8_dualcopy_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_fp32_ieee(self) -> float:
        return 1.0

    @property
    def eta_cube_hf32(self) -> float:
        return 1.0

    @property
    def eta_cube_mxfp8_blockscaled(self) -> float:
        return 1.0

    @property
    def eta_simt_reg_fma_vs_p11(self) -> float:
        return self.simt_reg_fma_gops_per_aiv / self.ascendc_l0_reference_p50["P11_simt_scalar_gflops_per_aiv"]

    @property
    def eta_simt_ub_fma_vs_p11(self) -> float:
        return self.simt_ub_fma_gops_per_aiv / self.ascendc_l0_reference_p50["P11_simt_scalar_gflops_per_aiv"]

    @property
    def eta_simd_sfu_exp_vs_p08(self) -> float:
        return self.simd_sfu_exp_gops_per_aiv / self.ascendc_l0_reference_p50["P08_vec_sfu_gops_per_aiv"]

    def ub_ceiling_bytes(self, *, uses_simt: bool) -> int:
        """Return verified usable UB ceiling for ``T.SimtVF`` vs ``T.SimdVF``."""
        return self.simt_usable_ub_bytes if uses_simt else self.simd_usable_ub_bytes

    def dispatch_floor_us(
        self, *, aclgraph_captured: bool = True, callee_alloc: bool = False,
    ) -> float:
        """Return per-op dispatch latency (us) for ACLGraph replay vs eager tvm_ffi."""
        if aclgraph_captured:
            return self.aclgraph_issue_us
        return self.eager_tvm_ffi_callee_alloc_us if callee_alloc else self.eager_tvm_ffi_prealloc_us

    def cube_attainment(
        self,
        dtype: str,
        *,
        epilogue: str = "fixpipe",
        blockscaled: bool = False,
        hf32: bool = False,
    ) -> float:
        """Return capped (<= 1.0) Cube attainment multiplier vs AscendC L0."""
        dt = str(dtype or "").strip().lower()
        if not dt:
            raise ModelingError("tilelang_cube_attainment_dtype_required")
        epi = str(epilogue or "").strip().lower()
        if epi not in _VALID_CUBE_EPILOGUES:
            raise ModelingError(f"tilelang_cube_attainment_epilogue_unsupported:{epi}")
        if blockscaled:
            if dt not in _MXFP8_DTYPE_NAMES | _FP8_E4M3_DTYPE_NAMES:
                raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}:blockscaled")
            if hf32:
                raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:hf32")
            if epi != "fixpipe":
                raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:{epi}")
            return 1.0
        if dt in _MXFP8_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}:non_blockscaled")
        if hf32 and dt not in _FP32_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:hf32")
        if (dt in _FP8_E4M3_DTYPE_NAMES and epi == "atomic_add") or (dt in _FP32_DTYPE_NAMES and epi != "fixpipe"):
            raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:{epi}")
        if dt not in _BF16_DTYPE_NAMES | _FP8_E4M3_DTYPE_NAMES | _FP32_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}")
        # TileLang and AscendC issue on the same physical Cube pipe.
        return 1.0

    def dma_attainment(
        self,
        stages: int = TILELANG_DMA_STAGE_DOUBLE,
        *,
        uses_simt: bool | None = None,
        rw_pattern: str = "rw11",
    ) -> float:
        """Return capped (<= 1.0) DMA copy attainment for ``T.Pipelined`` stages or RW2:1."""
        if type(stages) is not int or stages < TILELANG_DMA_STAGE_SINGLE:
            raise ModelingError(f"tilelang_dma_stages_invalid:{stages}")
        pattern = str(rw_pattern or "rw11").strip().lower()
        if pattern not in ("rw11", "rw21"):
            raise ModelingError(f"tilelang_dma_pattern_invalid:{rw_pattern}")
        if pattern == "rw21" and uses_simt is None:
            raise ModelingError("tilelang_dma_rw21_requires_uses_simt")
        reads = 2 if pattern == "rw21" else 1
        read_time = reads / self.ascendc_l0_reference_p50["P01_hbm_read_gbps"]
        write_time = 1 / self.ascendc_l0_reference_p50["P01_hbm_write_gbps"]
        shared_time = (reads + 1) / self.ascendc_l0_reference_p50[f"P01_hbm_{pattern}_gbps"]
        pipeline_time = read_time + write_time if stages == TILELANG_DMA_STAGE_SINGLE else max(read_time, write_time)
        return shared_time / max(shared_time, pipeline_time)

    def vector_gops_per_aiv(self, *, uses_simt: bool, op_kind: str | None = None) -> float:
        """Return calibrated per-AIV vector throughput (Gops/s/AIV) for SimtVF or SimdVF."""
        kind = str(op_kind or ("ub_fma" if uses_simt else "ub_stream")).strip().lower()
        if uses_simt:
            table = {
                "ub_fma": self.simt_ub_fma_gops_per_aiv,
                "reg_fma": self.simt_reg_fma_gops_per_aiv,
                "ub_exp": self.simt_ub_exp_gops_per_aiv,
                "sfu_exp": self.simt_ub_exp_gops_per_aiv,
                "reg_exp": self.simt_reg_exp_gops_per_aiv,
                "reduce": self.simt_reducer_sum_gops_per_aiv,
            }
        else:
            table = {
                "ub_stream": self.simd_ub_stream_vadd_gops_per_aiv,
                "reg_alu": self.simd_reg_alu_gops_per_aiv,
                "sfu_exp": self.simd_sfu_exp_gops_per_aiv,
                "exp": self.simd_sfu_exp_gops_per_aiv,
            }
        rate = table.get(kind)
        if rate is None:
            raise ModelingError(f"tilelang_vector_mode_invalid:{kind}")
        return float(rate)

    def vector_ops_per_s_per_aiv(self, *, uses_simt: bool, op_kind: str | None = None) -> float:
        """Return calibrated per-AIV vector throughput in elementary ops/s/AIV."""
        return self.vector_gops_per_aiv(uses_simt=uses_simt, op_kind=op_kind) * TILELANG_OPS_PER_GOP

    def simt_vs_simd_ub_wall_warning(self, ub_live_bytes: int) -> str | None:
        """Return explicit ACL 107000 UB-wall warning when live bytes fall in (216 KiB, 248 KiB]."""
        live = int(ub_live_bytes)
        if self.simt_usable_ub_bytes < live <= self.simd_usable_ub_bytes:
            live_kib = float(live) / TILELANG_BYTES_PER_KIB
            simt_kib = float(self.simt_usable_ub_bytes) / TILELANG_BYTES_PER_KIB
            simd_kib = float(self.simd_usable_ub_bytes) / TILELANG_BYTES_PER_KIB
            return (
                f"UB live footprint {live} B ({live_kib:.1f} KiB) exceeds T.SimtVF "
                f"{simt_kib:.0f} KiB ({self.simt_usable_ub_bytes} B) ceiling "
                f"({TILELANG_ACL_UB_OVERFLOW_CODE}); requires T.SimdVF "
                f"(<= {simd_kib:.0f} KiB / {self.simd_usable_ub_bytes} B) or AscendC."
            )
        return None


def parse_tilelang_calibration(raw: Mapping[str, Any]) -> TileLangCalibration:
    """Read the TileLang lowering parameters from a sealed primitive envelope."""
    return _project_tilelang(parse_primitive_table(raw))


def _project_tilelang(table: PrimitiveTable) -> TileLangCalibration:
    if table.sku != "Ascend950DT_9582" or table.arch_preset != TILELANG_DEFAULT_ARCH_PRESET:
        raise ModelingError(f"tilelang_calibration_arch_unsupported:{table.sku}")
    simt = table.cell("P11_simt").parameters
    ub = simt["ub_ceilings_bytes"]
    rates = simt["vector_rates_per_aiv"]
    stars = table.cell("P15_rts_stars")
    dma = table.cell("P01_datacopy")
    eager_us = stars.sim_rate_p50("host_submit_ns") / 1000
    sha = table.envelope_sha256
    return TileLangCalibration(
        schema_version=table.schema_version, arch_preset=table.arch_preset,
        observed_silicon=table.sku, tilelang_version="0.1.15", bisheng_target="dav-3510",
        envelope_sha256=sha, ascendc_l0_envelope_sha256=sha,
        total_ub_per_aiv=ub["total_ub_per_aiv"], simd_usable_ub_bytes=ub["simd_usable_ub_bytes"],
        simt_usable_ub_bytes=ub["simt_usable_ub_bytes"],
        simt_recommended_user_ub_bytes=ub["simt_recommended_user_ub_bytes"],
        empirical_simt_launch_fail_dyn_ubuf_bytes=ub["empirical_simt_launch_fail_dyn_ubuf_bytes"],
        aclgraph_supported=True, aclgraph_issue_us=stars.parameters["aclgraph_replay_issue_ns"] / 1000,
        eager_tvm_ffi_prealloc_us=eager_us, eager_tvm_ffi_callee_alloc_us=eager_us, jit_compile_ms=None,
        v_mte3_set_wait_pair_ns=table.cell("P12_intracore_flag").parameters["v_mte3_set_wait_pair_ns"],
        simt_reg_fma_gops_per_aiv=rates["simt_reg_fma_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simt_reg_exp_gops_per_aiv=rates["simt_reg_exp_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simt_ub_fma_gops_per_aiv=rates["simt_ub_fma_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simt_ub_exp_gops_per_aiv=rates["simt_ub_exp_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simt_reducer_sum_gops_per_aiv=rates["simt_reduce_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simd_reg_alu_gops_per_aiv=rates["simd_reg_alu_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simd_ub_stream_vadd_gops_per_aiv=rates["simd_ub_stream_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simd_sfu_exp_gops_per_aiv=rates["simd_sfu_exp_ops_per_s"] / TILELANG_OPS_PER_GOP,
        simd_vcvt_bf16_gbps_per_aiv=rates["simd_cast_bytes_per_s"] / TILELANG_OPS_PER_GOP,
        ascendc_l0_reference_p50=MappingProxyType({
            **{f"P01_hbm_{kind}_gbps": dma.sim_rate_p50(f"hbm_{kind}_bytes_per_s") / TILELANG_OPS_PER_GOP
               for kind in ("read", "write", "rw11", "rw21")},
            "P11_simt_scalar_gflops_per_aiv": simt["simt_scalar_flops_per_s_per_aiv_p50"] / TILELANG_OPS_PER_GOP,
            "P08_vec_sfu_gops_per_aiv": table.sim_rate_p50("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
            / TILELANG_OPS_PER_GOP,
        }),
    )


@lru_cache(maxsize=TILELANG_CALIBRATION_CACHE_SIZE)
def _load_tilelang_calibration_cached(
    canonical_arch: str, directory_str: str, verify_pinned_sha: bool,
) -> TileLangCalibration:
    directory = Path(directory_str)
    table = load_primitives(directory / TILELANG_SEALED_FILES[canonical_arch], primitives_dir=directory)
    if verify_pinned_sha and table.envelope_sha256 != TILELANG_SEALED_ENVELOPE_SHA256[canonical_arch]:
        raise ModelingError("tilelang_calibration_sha256_mismatch")
    return _project_tilelang(table)


def load_tilelang_calibration(
    arch_preset: str = TILELANG_DEFAULT_ARCH_PRESET,
    *,
    primitives_dir: Path | None = None,
) -> TileLangCalibration:
    """Load, verify, and cache the sealed TileLang calibration table for ``arch_preset``."""
    canonical = _canonical_arch_preset(arch_preset)
    directory = default_primitives_dir() if primitives_dir is None else Path(primitives_dir)
    return _load_tilelang_calibration_cached(
        canonical, str(directory.resolve()), primitives_dir is None,
    )


def try_load_tilelang_calibration(
    arch_preset: str,
    *,
    primitives_dir: Path | None = None,
) -> TileLangCalibration | None:
    """Return sealed ``TileLangCalibration`` when ``arch_preset`` is supported, else ``None``."""
    try:
        canonical = _canonical_arch_preset(arch_preset)
    except ModelingError:
        return None
    directory = default_primitives_dir() if primitives_dir is None else Path(primitives_dir)
    return _load_tilelang_calibration_cached(
        canonical, str(directory.resolve()), primitives_dir is None,
    )


__all__ = [
    "TILELANG_ACL_UB_OVERFLOW_CODE",
    "TILELANG_ARCH_ALIASES",
    "TILELANG_CALIBRATION_SCHEMA_VERSION",
    "TILELANG_DEFAULT_ARCH_PRESET",
    "TILELANG_DMA_STAGE_DOUBLE",
    "TILELANG_DMA_STAGE_SINGLE",
    "TILELANG_DMA_STAGE_TRIPLE",
    "TILELANG_SEALED_ENVELOPE_SHA256",
    "TILELANG_SEALED_FILES",
    "TileLangCalibration",
    "compute_tilelang_envelope_sha256",
    "load_tilelang_calibration",
    "parse_tilelang_calibration",
    "try_load_tilelang_calibration",
]
