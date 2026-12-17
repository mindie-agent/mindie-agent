# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A MLA prolog physics and native rotary geometry."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import accumulate

from mindie_agent.contracts import lookup_abi_signature
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ParallelBranchSpec,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, grouped_cache_conversion_work
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.operators import Work
from mindie_agent.sim.schema.physical_mechanisms import DAV_3510_PRESET

from .prolog_physics import A5_L0_RELEASE_FLAGS_PER_TILE as A5_L0_RELEASE_FLAGS_PER_TILE
from .prolog_physics import A5_LOAD_DATA_OPS_PER_TILE as A5_LOAD_DATA_OPS_PER_TILE
from .prolog_physics import A5_PROJECTION_BASE_K_BYTES as A5_PROJECTION_BASE_K_BYTES
from .prolog_physics import A5_PROJECTION_BASE_N as A5_PROJECTION_BASE_N
from .prolog_physics import A5_PROJECTION_L1_K_STEPS as A5_PROJECTION_L1_K_STEPS
from .prolog_physics import A5_QCQR_BASE_K_BYTES as A5_QCQR_BASE_K_BYTES
from .prolog_physics import A5_QCQR_WIDE_BASE_N as A5_QCQR_WIDE_BASE_N
from .prolog_physics import A5_QCQR_WIDE_MAX_ROWS as A5_QCQR_WIDE_MAX_ROWS
from .prolog_physics import A5_QN_BASE_K as A5_QN_BASE_K
from .prolog_physics import A5_QN_NARROW_K as A5_QN_NARROW_K
from .prolog_physics import ABI_DSL as ABI_DSL
from .prolog_physics import BF16_BYTES as BF16_BYTES
from .prolog_physics import C8_BLOCK_SIZE as C8_BLOCK_SIZE
from .prolog_physics import C8_QUANT_OPS_PER_ELEM as C8_QUANT_OPS_PER_ELEM
from .prolog_physics import COMPENSATED_SUM_OPS_PER_ELEM as COMPENSATED_SUM_OPS_PER_ELEM
from .prolog_physics import CQ_SCALE_SLOT_BYTES as CQ_SCALE_SLOT_BYTES
from .prolog_physics import DEFAULT_KV_LORA_RANK as DEFAULT_KV_LORA_RANK
from .prolog_physics import DEFAULT_QK_ROPE_DIM as DEFAULT_QK_ROPE_DIM
from .prolog_physics import DEFAULT_STEP_BATCH as DEFAULT_STEP_BATCH
from .prolog_physics import FP32_BYTES as FP32_BYTES
from .prolog_physics import FRACTAL_K_BF16 as FRACTAL_K_BF16
from .prolog_physics import FRACTAL_K_BYTE as FRACTAL_K_BYTE
from .prolog_physics import FRACTAL_MN as FRACTAL_MN
from .prolog_physics import GM_TRANSFER_ALIGNMENT_BYTES as GM_TRANSFER_ALIGNMENT_BYTES
from .prolog_physics import GROUP_COMPUTE_MIN_HEADS as GROUP_COMPUTE_MIN_HEADS
from .prolog_physics import HIGH_THROUGHPUT_NOPE_WIDTH as HIGH_THROUGHPUT_NOPE_WIDTH
from .prolog_physics import INT32_BYTES as INT32_BYTES
from .prolog_physics import KV_FIXED_N_MIN_AIC as KV_FIXED_N_MIN_AIC
from .prolog_physics import KV_QUANT_NONE as KV_QUANT_NONE
from .prolog_physics import KV_QUANT_PER_TENSOR as KV_QUANT_PER_TENSOR
from .prolog_physics import KV_QUANT_PER_TILE as KV_QUANT_PER_TILE
from .prolog_physics import MATMUL_OUTPUT_BYTES as MATMUL_OUTPUT_BYTES
from .prolog_physics import MATRIX_N_MIN as MATRIX_N_MIN
from .prolog_physics import MS_PER_SECOND as MS_PER_SECOND
from .prolog_physics import MX_GROUP_SIZE as MX_GROUP_SIZE
from .prolog_physics import MX_QUANT_OPS_PER_ELEM as MX_QUANT_OPS_PER_ELEM
from .prolog_physics import NATIVE_MAX_HEADS as NATIVE_MAX_HEADS
from .prolog_physics import NATIVE_NO_ROPE_NOPE_DIM as NATIVE_NO_ROPE_NOPE_DIM
from .prolog_physics import NATIVE_SUPPORTED_HIDDEN_SIZES as NATIVE_SUPPORTED_HIDDEN_SIZES
from .prolog_physics import NATIVE_SUPPORTED_NOPE_DIMS as NATIVE_SUPPORTED_NOPE_DIMS
from .prolog_physics import NATIVE_SUPPORTED_Q_LORA_RANKS as NATIVE_SUPPORTED_Q_LORA_RANKS
from .prolog_physics import NS_PER_MS as NS_PER_MS
from .prolog_physics import PAGED_CACHE_MODES as PAGED_CACHE_MODES
from .prolog_physics import PRECISIONS as PRECISIONS
from .prolog_physics import RMSNORM_OPS_PER_ELEM as RMSNORM_OPS_PER_ELEM
from .prolog_physics import ROPE_OPS_PER_ELEM as ROPE_OPS_PER_ELEM
from .prolog_physics import SLOT_INDEX_BYTES as SLOT_INDEX_BYTES
from .prolog_physics import SPLIT_M_HEADS as SPLIT_M_HEADS
from .prolog_physics import SPLIT_M_HIDDEN_SIZES as SPLIT_M_HIDDEN_SIZES
from .prolog_physics import SPLIT_M_MIN_TOKENS as SPLIT_M_MIN_TOKENS
from .prolog_physics import SUPPORTED_KV_MODES as SUPPORTED_KV_MODES
from .prolog_physics import SUPPORTED_WEIGHT_MODES as SUPPORTED_WEIGHT_MODES
from .prolog_physics import WAVE_STEP_BATCH as WAVE_STEP_BATCH
from .prolog_physics import WEIGHT_QUANT_BF16 as WEIGHT_QUANT_BF16
from .prolog_physics import WEIGHT_QUANT_FP8 as WEIGHT_QUANT_FP8
from .prolog_physics import WEIGHT_QUANT_INT8 as WEIGHT_QUANT_INT8
from .prolog_physics import WEIGHT_QUANT_MXFP8 as WEIGHT_QUANT_MXFP8
from .prolog_physics import PrologContract as PrologContract
from .prolog_physics import (
    _a5_matrix_tile,
    _activation,
    _align,
    _Chunk,
    _Demand,
    _DemandCounter,
    _dequant_opt_enabled,
    _dual_rows,
    _leaf_wave,
    _LeafRates,
    _logical_matrix,
    _MatrixPanel,
    _native_workspace_bytes,
    _parts,
    _Phase,
    _plane,
    _Product,
    _products,
    _repeat_demand,
    _token_chunks,
    _transfer,
    _transfer_operands,
    _TransferOperand,
    _weight,
)
from .prolog_physics import ceil_div as ceil_div
from .prolog_physics import fractal_issues as fractal_issues
from .prolog_physics import native_contract_supported as native_contract_supported
from .prolog_physics import step_batch as step_batch
from .prolog_physics import uses_split_m as uses_split_m
from .prolog_physics import w_uk_ownership as w_uk_ownership

SOURCE_REF = SourceRef(
    repository="cann/ops-transformer",
    revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
    relative_path="attention/mla_prolog/op_host/mla_prolog_tiling_check.cpp",
    source_sha256="5e34239dabdf9a159d41b542401fc2bcf7c3551b6e6695c5d761dff5638e6d57",
)
FAMILY = "mla_prolog"
ABI_V3 = cann_symbols.MlaPrologV3


def _required_abi_id(symbol: str) -> str:
    signature = lookup_abi_signature(name=symbol)
    if signature is None:
        raise ModelingError(f"mla_prolog_abi_signature_missing:{symbol}")
    return signature.abi_id


ABI_V3_NZ = _required_abi_id(cann_symbols.MlaPrologV3WeightNz)
ABI_V4_NZ = _required_abi_id(cann_symbols.MlaPrologV4WeightNz)
ABI_MLAPO = "aclnnMlaPreprocess"
_MLAPO_CSRC_MAX_TOKENS = 1024
_QA_SPLIT_PARTS = 4
_QA_SPLIT_LIMIT = 64
_QA_PARTIAL_LIMIT = 8
_QA_GLOBAL_RANK = 1536
_KVA_NARROW = 32
_KVA_WIDE = 64
_SPLIT_M_ZERO_CHUNK = 512
_MLAPO_DEQUANT_OPS = 4  # Bias, convert, scale and convert to BF16.
_V3_ABI_ID = _required_abi_id(ABI_V3)
V3_ABIS = frozenset({ABI_V3, ABI_V3_NZ, ABI_MLAPO})
LEGACY_V3_IMPLEMENTATION = "ascend_mla_prolog_v3"
_SYMBOLS_BY_IMPLEMENTATION = {
    LEGACY_V3_IMPLEMENTATION: V3_ABIS,
    "ascend_mla_prolog_v4": frozenset({ABI_V4_NZ}),
    _V3_ABI_ID: frozenset({ABI_V3}),
    ABI_V3: frozenset({ABI_V3}),
    ABI_V3_NZ: frozenset({ABI_V3_NZ}),
    ABI_V4_NZ: frozenset({ABI_V4_NZ}),
    ABI_MLAPO: frozenset({ABI_MLAPO}),
}
_DEFERRED_PRIMITIVES = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")
_MATRIX_WEIGHT_PORTS = {
    "mm1_wdqkv": ("wdqkv",), "mm2_wuq": ("wuq", "weight_uq_qr"), "mm3_wuk": ("wuk", "weight_uk"),
    "mm1_cq": ("weight_dq", "w_dq", "wdqkv"), "mm2_ckv_kr": ("weight_dkv_kr", "w_dkv_kr", "wdqkv"),
    "mm3_qc_qr": ("weight_uq_qr", "w_uq_qr", "wuq"), "mm4_w_uk": ("weight_uk", "w_uk", "wuk"),
}
_MATRIX_SCALE_PORTS = {"mm1_cq": ("descale_0",), "mm2_ckv_kr": ("descale_0",), "mm3_qc_qr": ("descale_1",)}


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _vector_operands(
    rows: int, width: int, parts: tuple[tuple[int, Slot[PortName]], ...],
) -> tuple[_TransferOperand, ...]:
    bound = tuple((size, port) for size, port in parts if size and port.present)
    scratch = width - sum(size for size, _ in bound)
    return (
        *((_TransferOperand("scratch", (_plane(rows, scratch),)),) if scratch else ()),
        *(_TransferOperand(port.value.value, (_plane(rows, size),), port) for size, port in bound),
    )


@dataclass
class _ChunkGraph:
    contract: PrologContract
    rows: int
    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    l2: bool
    fixpipe_alignment: int | None
    phases: list[_Phase]
    input_ports: tuple[TensorPortContract, ...]
    output_ports: tuple[TensorPortContract, ...]
    cq_scale_slot_rows: int = 0
    token_runs: tuple[tuple[int, int], ...] = ()
    split_m: bool = False
    step_rows: int = 0
    separate_cache_planes: bool = False

    def add(self, name: str, after: tuple[str, ...], demands: Iterable[_Demand]) -> str:
        self.phases.append(_Phase(name, after, tuple(demands)))
        return name

    def _slices(self, product: _Product) -> list[tuple[int, int, int]]:
        name, n, _, groups, dtype = product
        k0 = FRACTAL_K_BF16 if dtype == "bf16" else FRACTAL_K_BYTE
        c = self.contract
        if groups > 1 or name in {"mm4_w_uk", "mm3_wuk"}:
            per, _ = w_uk_ownership(groups, len(self.aics))
            return [(n, start, min(per, groups - start)) for start in range(0, groups, per)]
        if name == "mm1_wdqkv":
            # The fused down-projection divides entire NZ strips over all AICs.
            stripes = _parts(ceil_div(n, k0), min(len(self.aics), ceil_div(n, k0)))
            return [(min(size * k0, n - (end - size) * k0), (end - size) * k0, 1)
                    for size, end in zip(stripes, accumulate(stripes), strict=True)]
        if name == "mm1_cq" and c.qa_split_parts > 1:
            count = len(self.aics) // c.qa_split_parts
            if not count:
                raise ModelingError("mla_prolog_qa_split_requires_four_aics")
            width = _align(ceil_div(n, count), k0)
            return [(min(width, n - start), start, 1)
                    for start in range(0, n, width) for _ in range(c.qa_split_parts)]
        if name == "mm2_ckv_kr" and c.kva_width:
            width = max(c.kva_width, _align(ceil_div(n, len(self.aics)), c.kva_width))
            return [(min(width, n - start), start, 1) for start in range(0, n, width)]
        granule = k0
        if name == "mm3_qc_qr" and _dequant_opt_enabled(c):
            granule = c.qk_nope_head_dim + c.qk_rope_head_dim
        width = _align(ceil_div(n, len(self.aics)), granule)
        if name == "mm1_cq":
            width = max(width, MATRIX_N_MIN)
        if name == "mm2_ckv_kr" and len(self.aics) >= KV_FIXED_N_MIN_AIC:
            width = max(width, MATRIX_N_MIN)
        if len(self.aics) == 1:
            width = n
        return [(min(width, n - start), start, 1) for start in range(0, n, width)]

    def matrix(self, product: _Product, dependencies: tuple[str, ...] = ()) -> str:
        name, n, k, groups, dtype = product
        acc_bytes = MATMUL_OUTPUT_BYTES[dtype]
        k0 = FRACTAL_K_BF16 if dtype == "bf16" else FRACTAL_K_BYTE
        c, rows = self.contract, self.rows
        slices = self._slices(product)
        partial_qa = name == "mm1_cq" and c.qa_split_parts > 1
        if partial_qa:
            k //= c.qa_split_parts
            acc_bytes = FP32_BYTES

        activation_port = (
            _operand_port(self.input_ports, "token_x", "x", "hidden_states", "input")
            if name in {"mm1_cq", "mm2_ckv_kr"} else EMPTY_SLOT
        )
        weight_names = _MATRIX_WEIGHT_PORTS.get(name, ())
        weight_port = _operand_port(self.input_ports, *weight_names)
        scale_port = _operand_port(
            self.input_ports, *(role + "_scale" for role in weight_names), *(_MATRIX_SCALE_PORTS.get(name) or ()),
        )
        if not scale_port.present:
            scale_port = weight_port
        result_port = (
            _operand_port(self.output_ports, "query_out", "q_out", "query", "query_nope", "q_nope")
            if name in {"mm4_w_uk", "mm3_wuk"} and not c.query_quant_mode else EMPTY_SLOT
        )
        reads, operands, cubes, publish = [], [], [], []
        for owner, (cols, start, batches) in zip(self.aics[:len(slices)], slices, strict=True):
            # CANN INT8 full-quant AIC loads pure INT8 operands; AIV consumes FP32 scales.
            per_token = name not in {"mm4_w_uk", "mm3_wuk"} and c.per_token_quant
            width = k if per_token else _activation(k, dtype)
            activation: tuple[AddressRun, ...] = (_plane(rows, width),)
            if self.token_runs and name in {"mm1_cq", "mm2_ckv_kr"}:
                activation = tuple(_plane(count, width, offset=offset * width) for offset, count in self.token_runs)
            issued_k = _align(k, 2 * MX_GROUP_SIZE) if dtype == DTypeCode.MXFP8.value else k
            weight = _weight(cols, issued_k, dtype, k0)
            if name in {"mm4_w_uk", "mm3_wuk"}:
                head_width = k if c.weight_quant_mode != WEIGHT_QUANT_BF16 else k + c.qk_rope_head_dim
                stride = head_width * BF16_BYTES
                activation = tuple(_plane(rows, k * BF16_BYTES, stride=stride * c.num_heads,
                                          offset=head * stride)
                                   for head in range(start, start + batches))
                head_payload_stride = weight[0].rows * weight[0].row_bytes
                weight_payload = tuple(
                    _plane(weight[0].rows, weight[0].row_bytes, offset=head * head_payload_stride)
                    for head in range(start, start + batches)
                )
                weight_scales: tuple[AddressRun, ...] = ()
            else:
                weight_payload = (weight[0],)
                weight_scales = () if per_token or c.abi == ABI_MLAPO else weight[1:]
            logical_weight = cols * k * (BF16_BYTES if dtype == "bf16" else 1)
            access = _transfer_operands(
                owner, "aic", "mte2_aic", name, (
                    _TransferOperand("act", activation, activation_port),
                    _TransferOperand("weight", weight_payload, weight_port, batches * logical_weight),
                    _TransferOperand("weight_scale", weight_scales, scale_port),
                ), l2=self.l2,
            )
            base_n, _, _ = _a5_matrix_tile(name, rows, k, dtype)
            repeats = ceil_div(cols, base_n) * batches
            a_bytes = _align(rows, FRACTAL_MN) * issued_k * (BF16_BYTES if dtype == DTypeCode.BF16.value else 1) * repeats
            b_bytes = sum(run.rows * run.row_bytes for run in weight_payload)
            scales = (sum(run.rows * run.row_bytes for run in weight_scales)
                      + _align(rows, FRACTAL_MN) * (width - k) * repeats) if dtype == "mxfp8" else 0
            panel = Slot.of(_MatrixPanel(rows, cols, k, batches, dtype, a_bytes, b_bytes, scales))
            reads.append(replace(access, panel=panel))
            operands.append(_Demand(owner, "aic", Work(resources={"mte1": a_bytes + b_bytes + scales}), panel=panel))
            issues, issued = fractal_issues(rows, cols, issued_k, k0)
            cubes.append(_Demand(owner, "aic", Work(matrix={dtype: issued * batches}), (
                ("logical_flops", 2 * rows * cols * k * batches), ("fractal_issues", issues * batches),
                ("issued_flops", issued * batches), ("heads", batches),
            )))
            if c.is_dsl:
                # The physical accumulator split has two equal row halves, including tail padding.
                half = _align(rows, FRACTAL_MN) // 2
                for peer, logical_rows in zip(self.aivs, _dual_rows(rows), strict=True):
                    sink = _transfer(owner, "aic", "fixpipe", name,
                                     _plane(half, _align(cols, FRACTAL_MN) * acc_bytes),
                                     write=True, gm=False, alignment=self.fixpipe_alignment,
                                     logical_bytes=logical_rows * cols * acc_bytes)
                    publish.append(replace(sink, audit_entries=(*sink.audit_entries, _DemandCounter("aiv_destination", peer))))
            else:
                offset, stride = (start * n, n * groups) if name in {"mm4_w_uk", "mm3_wuk"} else (start, n)
                output = _plane(rows, cols * batches * acc_bytes, stride=stride * acc_bytes,
                                offset=offset * acc_bytes)
                publish.append(_transfer(owner, "aic", "fixpipe", name, output, write=True,
                                         l2=self.l2, alignment=self.fixpipe_alignment, operand_port=result_port))

        load = self.add(name + "_mte2_aic", dependencies, reads)
        operand = self.add(name + "_mte1", (load,), operands)
        cube = self.add(name + "_cube", (operand,), cubes)
        dst = "ub" if c.is_dsl else "gm"
        return self.add(name + "_fixpipe_" + dst, (cube,), publish)

    def _mlapo_dequant(self, product: _Product, after: str, index: int) -> str:
        """PpMatmulW8a8Aiv splits each AIC tile over the two vector sub-blocks."""
        name = f"dequant{index + 1}"
        width = product[1]
        bias = _operand_port(self.input_ports, f"bias_{index}")
        scale = _operand_port(self.input_ports, f"descale_{index}")
        reads: list[_Demand] = []
        compute: list[_Demand] = []
        stores: list[_Demand] = []
        half = self.rows // 2
        for tile, (cols, start, _) in enumerate(self._slices(product)):
            for lane, rows in enumerate((half, self.rows - half)):
                if not rows:
                    continue
                owner = self.aivs[2 * tile + lane]
                offset = start + lane * half * width
                reads.append(_transfer_operands(owner, "aiv", "mte2_aiv", name, (
                    _TransferOperand("acc", (_plane(rows, cols * INT32_BYTES, stride=width * INT32_BYTES, offset=offset * INT32_BYTES),)),
                    _TransferOperand("bias", (_plane(1, cols * INT32_BYTES, offset=start * INT32_BYTES),), bias),
                    _TransferOperand("descale", (_plane(1, cols * FP32_BYTES, offset=start * FP32_BYTES),), scale),
                ), l2=self.l2))
                # INT32 bias addition, FP32 conversion, multiply and BF16 conversion.
                compute.append(_Demand(owner, "aiv", Work(resources={"vector": _MLAPO_DEQUANT_OPS * rows * cols})))
                stores.append(_transfer(owner, "aiv", "mte3", name, _plane(
                    rows, cols * BF16_BYTES, stride=width * BF16_BYTES, offset=offset * BF16_BYTES,
                ), write=True, l2=self.l2))
        load = self.add(name + "_mte2_aiv", (after,), reads)
        calculated = self.add(name + "_vector", (load,), compute)
        return self.add(name + "_mte3_gm", (calculated,), stores)

    def _mlapo(self, count: int) -> _Chunk:
        """A3 SFA statically quantizes already normalized hidden states."""
        c = self.contract
        dqkv, uq, uk = _products(c)
        rank, latent, rope, heads = c.q_lora_rank, c.kv_lora_rank, c.qk_rope_head_dim, c.num_heads
        x = _operand_port(self.input_ports, "token_x", "x", "hidden_states", "input", "output", "norm")
        tables = tuple((rope * BF16_BYTES, _operand_port(self.input_ports, role)) for role in ("sin", "cos"))

        def quant_params(index: int) -> tuple[tuple[int, Slot[PortName]], ...]:
            return ((BF16_BYTES, _operand_port(self.input_ports, f"quant_scale_{index}")),
                    (1, _operand_port(self.input_ports, f"quant_offset_{index}")))

        quant = self.vector(
            "quant1", (), read_rows=c.hidden_size * BF16_BYTES, params=BF16_BYTES + 1,
            read_ports=((c.hidden_size * BF16_BYTES, x),), param_ports=quant_params(0),
            ops=c.hidden_size * C8_QUANT_OPS_PER_ELEM, write_rows=c.hidden_size,
        )
        first = self._mlapo_dequant(dqkv, self.matrix(dqkv, (quant,)), 0)
        cq = self.vector(
            "cq_norm", (first,), read_rows=rank * BF16_BYTES, params=(2 * rank + 1) * BF16_BYTES + 1,
            param_ports=((rank * BF16_BYTES, _operand_port(self.input_ports, "gamma_1")),
                         (rank * BF16_BYTES, _operand_port(self.input_ports, "beta_1")), *quant_params(1)),
            ops=rank * (RMSNORM_OPS_PER_ELEM + 1 + C8_QUANT_OPS_PER_ELEM), rmsnorm_width=rank,
            write_rows=rank + (rank * BF16_BYTES if c.emit_query_norm_out else 0),
        )
        self.vector(
            "kv_cache", (first,), read_rows=(latent + (1 + len(tables)) * rope) * BF16_BYTES + INT32_BYTES,
            read_ports=(*tables, (INT32_BYTES, _operand_port(self.input_ports, "slot_mapping"))),
            params=latent * BF16_BYTES, param_ports=((latent * BF16_BYTES, _operand_port(self.input_ports, "gamma_2")),),
            ops=latent * RMSNORM_OPS_PER_ELEM + rope * ROPE_OPS_PER_ELEM, rmsnorm_width=latent, write_rows=c.kv_row_bytes,
        )
        second = self._mlapo_dequant(uq, self.matrix(uq, (cq,)), 1)
        self.vector(
            "query_rope", (second,), read_rows=(heads + 2) * rope * BF16_BYTES, read_ports=tables,
            ops=heads * rope * ROPE_OPS_PER_ELEM, write_rows=heads * rope * BF16_BYTES,
        )
        self.matrix(uk, (second,))
        return _Chunk(count, tuple(self.phases), _native_workspace_bytes(c, self.rows, split_m=False))

    def _paired_query_vector(
        self, name: str, after: tuple[str, ...], *, read_rows: int, params: int, ops: int, write_rows: int,
        read_ports: tuple[tuple[int, Slot[PortName]], ...],
    ) -> str:
        """Partition heads across MM3 owner pairs, including a one-token decode."""
        c = self.contract
        blocks = self._slices(_products(c)[2])
        if len(self.aivs) < 2 * len(blocks):
            raise ModelingError("mla_prolog_dequant_requires_paired_aivs")
        sink = (_operand_port(self.output_ports, "query_rope_out", "q_rope_out", "query_rope", "q_rope")
                if name == "query_rope" else _operand_port(self.output_ports, "query_out", "q_out", "query",
                                                            "query_nope", "q_nope")
                if name == "query_quant" else EMPTY_SLOT)
        reads: list[_Demand] = []
        compute: list[_Demand] = []
        stores: list[_Demand] = []
        tables = sum(size for size, _ in read_ports)
        for idx, (cols, _, _) in enumerate(blocks):
            heads = cols // (c.qk_nope_head_dim + c.qk_rope_head_dim)
            for lane, owner in enumerate(self.aivs[2 * idx:2 * idx + 2]):
                def part(width: int, heads: int = heads, lane: int = lane) -> int:
                    span = width * heads // c.num_heads
                    return span // 2 if lane else span - span // 2

                # One sine/cosine table per Cube block, shared by its pair.
                ports = tuple((size // (2 * len(blocks)), port) for size, port in read_ports)
                width = part(read_rows - tables) + sum(size for size, _ in ports)
                operands = _vector_operands(self.rows, width, ports)
                if params:
                    operands += (_TransferOperand("params", (_plane(1, part(params)),)),)
                reads.append(_transfer_operands(owner, "aiv", "mte2_aiv", name, operands, l2=self.l2))
                compute.append(_Demand(owner, "aiv", Work(resources={"vector": self.rows * part(ops)})))
                stores.append(_transfer(owner, "aiv", "mte3", name, _plane(self.rows, part(write_rows)),
                                        operand_port=sink, write=True, l2=self.l2))
        load = self.add(name + "_mte2_aiv", after, reads)
        calculated = self.add(name + "_vector", (load,), compute)
        return self.add(name + "_mte3_gm", (calculated,), stores)

    def vector(
        self, name: str, after: tuple[str, ...], *, read_rows: int = 0, params: int = 0,
        ops: int, write_rows: int = 0, publish_scale: bool = False,
        owners_work: tuple[tuple[int, int], ...] = (),
        rmsnorm_width: int = 0, read_ports: tuple[tuple[int, Slot[PortName]], ...] = (),
        param_ports: tuple[tuple[int, Slot[PortName]], ...] = (),
    ) -> str:
        if (_dequant_opt_enabled(self.contract) and self.contract.abi != ABI_MLAPO
                and name in {"qc_dequant", "query_rope", "query_quant"}):
            return self._paired_query_vector(name, after, read_rows=read_rows, params=params, ops=ops,
                                             write_rows=write_rows, read_ports=read_ports)
        work = owners_work
        if not work:
            if self.contract.is_dsl:
                rows_by_owner: tuple[int, ...] = _dual_rows(self.rows)
                owners = self.aivs[:len(rows_by_owner)]
            else:
                owners = self.aivs[:self.rows]
                rows_by_owner = _parts(self.rows, len(owners))
            work = tuple((owner, rows) for owner, rows in zip(owners, rows_by_owner, strict=True) if rows)
        current = after
        if read_rows or params:
            load = self.add(name + "_mte2_aiv", current, (
                _transfer_operands(owner, "aiv", "mte2_aiv", tensor, _vector_operands(count, width, parts), l2=self.l2)
                for owner, rows in work
                for tensor, count, width, parts in (
                    (name, rows, read_rows, read_ports), (name + "_params", 1, params, param_ports),
                )
                if width
            ))
            current = (load,)
        compute = self.add(name + "_vector", current, (
            _Demand(owner, "aiv", Work(resources={"vector": rows * ops}),
                    rmsnorm_rows=rows if rmsnorm_width else 0, rmsnorm_width=rmsnorm_width)
            for owner, rows in work
        ))
        if publish_scale:
            self.add("cq_scale_mte3_gm", (compute,), (
                _transfer(owner, "aiv", "mte3", "cq_scale", _plane(rows, CQ_SCALE_SLOT_BYTES),
                          write=True, l2=self.l2)
                for owner, rows in work
            ))
        if not write_rows:
            return compute
        kv_port: Slot[PortName] = EMPTY_SLOT
        kr_port: Slot[PortName] = EMPTY_SLOT
        if name == "kv_cache":
            kv_port = _operand_port(self.output_ports, "kv_cache_out", "kv_cache", "kv_cache_ref", "key", "kv")
            kr_port = _operand_port(self.output_ports, "kr_cache_out", "kr_cache", "kr_cache_ref", "key_rope", "kr")
        if name == "kv_cache" and (self.separate_cache_planes or kr_port.present):
            # KV mode 3 stores FP32 per tile, independently of the weight
            # MX mode. A dedicated scale output may alias the packed cache.
            cache_scale = _operand_port(self.output_ports, "kv_cache_scale", "kv_scale", "scale_cache")
            packed_cache = self.contract.kv_cache_quant_mode == KV_QUANT_PER_TILE
            rope_bytes = self.contract.qk_rope_head_dim * BF16_BYTES
            scale_bytes = ceil_div(self.contract.kv_lora_rank, self.contract.tile_size) * FP32_BYTES if packed_cache else 0
            payload_bytes = write_rows - rope_bytes - scale_bytes
            paged = self.separate_cache_planes and self.contract.cache_mode in PAGED_CACHE_MODES
            return self.add(name + "_mte3_gm", (compute,), (
                _repeat_demand(_transfer_operands(
                    owner, "aiv", "mte3", name, (
                        _TransferOperand("kv", (_plane(1 if paged else rows, payload_bytes),), kv_port),
                        _TransferOperand("scale", (_plane(1 if paged else rows, scale_bytes),) if scale_bytes else (),
                                         cache_scale if cache_scale.present else kv_port),
                        _TransferOperand("kr", (_plane(1 if paged else rows, rope_bytes),) if rope_bytes else (), kr_port),
                    ), write=True, l2=self.l2,
                ), rows if paged else 1)
                for owner, rows in work
            ))
        result_port = kv_port
        scale_port: Slot[PortName] = EMPTY_SLOT
        scale_width = 0
        payload_width = write_rows
        if name == "query_rope":
            result_port = _operand_port(self.output_ports, "query_rope_out", "q_rope_out", "query_rope", "q_rope")
        elif name == "query_quant":
            result_port = _operand_port(self.output_ports, "query_out", "q_out", "query", "query_nope", "q_nope")
        elif name == "cq_norm" and self.contract.emit_query_norm_out:
            result_port = _operand_port(self.output_ports, "query_norm_out", "query_norm", "q_norm", "norm")
            scale_port = _operand_port(self.output_ports, "dequant_scale_q_norm_out", "query_norm_scale")
            if self.contract.abi == ABI_MLAPO:
                payload_width = self.contract.q_lora_rank * BF16_BYTES
            elif self.contract.weight_quant_mode == WEIGHT_QUANT_MXFP8:
                payload_width = self.contract.q_lora_rank
                scale_width = 2 * ceil_div(payload_width, 2 * MX_GROUP_SIZE)
            elif self.contract.per_token_quant:
                payload_width = self.contract.q_lora_rank
                scale_width = FP32_BYTES
        return self.add(name + "_mte3_gm", (compute,), (
            _transfer_operands(owner, "aiv", "mte3", name, _vector_operands(
                rows, write_rows, ((payload_width, result_port), (scale_width, scale_port)),
            ), write=True, l2=self.l2)
            for owner, rows in work
        ))

    def lower(self, count: int) -> _Chunk:
        c = self.contract
        if c.abi == ABI_MLAPO:
            return self._mlapo(count)
        rank, latent, heads = c.q_lora_rank, c.kv_lora_rank, c.num_heads
        nope, rope = c.qk_nope_head_dim, c.qk_rope_head_dim
        quantized = c.weight_quant_mode != WEIGHT_QUANT_BF16
        per_token = c.per_token_quant
        dequant_opt = _dequant_opt_enabled(c)
        if c.weight_quant_mode == WEIGHT_QUANT_MXFP8:
            mx_scales = 2 * ceil_div(rank, 2 * MX_GROUP_SIZE)
            # CANN always writes workspace deQuantScaleCqGm_ and adds optional
            # dequant_scale_q_norm_out when queryNormFlag == 1.
            norm_row = (
                rank + _align(mx_scales, CQ_SCALE_SLOT_BYTES)
                + (mx_scales if c.emit_query_norm_out else 0)
            )
        elif per_token:
            norm_row = rank + (FP32_BYTES if c.emit_query_norm_out else 0)
        else:
            norm_row = rank * BF16_BYTES
        rope_ops = rope * ROPE_OPS_PER_ELEM if c.do_rope else 0
        rope_tables = 2 * rope * BF16_BYTES if c.do_rope else 0
        rope_ports = (_operand_port(self.input_ports, "rope_sin", "sin"),
                      _operand_port(self.input_ports, "rope_cos", "cos"))
        slot_port = _operand_port(self.input_ports, "slot_mapping", "slot_indices")
        gamma_cq = _operand_port(self.input_ports, "rmsnorm_gamma_cq", "gamma_cq", "gamma_1")
        gamma_ckv = _operand_port(self.input_ports, "rmsnorm_gamma_ckv", "gamma_ckv", "gamma_2")
        mm1, mm2, mm3, *uk = _products(c)
        mm3_blocks = len(self._slices(mm3))
        cq_bytes, ckv_bytes, qcqr_bytes = (MATMUL_OUTPUT_BYTES[p[-1]] for p in (mm1, mm2, mm3))
        initial_dependencies: tuple[str, ...] = ()
        if self.split_m:
            # kernel_mla_prolog_split_m.h clears complete step slots from AIV0
            # before the corresponding Cube consumes them, including the tail.
            owner = self.aivs[0]
            fill = self.add("zero_workspace_vector", (), (
                _Demand(owner, "aiv", Work(resources={"vector": _SPLIT_M_ZERO_CHUNK})),
            ))
            cleared = self.add("zero_workspace_mte3_gm", (fill,), (
                _transfer_operands(owner, "aiv", "mte3", "zero_workspace", (
                    _TransferOperand("cq", (_plane(self.step_rows, rank * FP32_BYTES),)),
                    _TransferOperand("ckv_kr", (_plane(self.step_rows, (latent + rope) * FP32_BYTES),)),
                ), write=True),
            ))
            initial_dependencies = (cleared,)
        cq = self.matrix(mm1, initial_dependencies)
        ckv = self.matrix(mm2)
        cache_quant_ops = (
            grouped_cache_conversion_work(1, latent, c.tile_size)
            if c.kv_cache_quant_mode == KV_QUANT_PER_TILE
            else C8_QUANT_OPS_PER_ELEM * latent if c.kv_cache_quant_mode else 0
        )
        self.vector(
            "kv_cache", (ckv,), read_rows=mm2[1] * ckv_bytes
            + (FP32_BYTES if per_token else 0)
            + (rope_tables if dequant_opt else 0)
            + (SLOT_INDEX_BYTES if c.cache_mode in PAGED_CACHE_MODES else 0),
            params=latent * BF16_BYTES + ((latent + rope) * FP32_BYTES if per_token else 0),
            ops=latent * RMSNORM_OPS_PER_ELEM + rope_ops + cache_quant_ops,
            write_rows=c.kv_row_bytes, rmsnorm_width=latent,
            read_ports=(
                *((rope_tables // 2, port) for port in rope_ports if dequant_opt),
                (SLOT_INDEX_BYTES if c.cache_mode in PAGED_CACHE_MODES else 0, slot_port),
            ),
            param_ports=((latent * BF16_BYTES, gamma_ckv),),
        )
        cq_norm = self.vector(
            "cq_norm", (cq,), read_rows=rank * (FP32_BYTES * c.qa_split_parts if c.qa_split_parts > 1 else cq_bytes)
            + (FP32_BYTES if per_token else 0),
            params=rank * BF16_BYTES + (rank * FP32_BYTES if per_token else 0), ops=rank * (
                RMSNORM_OPS_PER_ELEM + (MX_QUANT_OPS_PER_ELEM if quantized else 0) + (c.qa_split_parts - 1)
            ), write_rows=norm_row, publish_scale=bool(self.cq_scale_slot_rows), rmsnorm_width=rank,
            param_ports=((rank * BF16_BYTES, gamma_cq),),
        )
        cq_ready = (cq_norm,)
        if self.cq_scale_slot_rows:
            # All launched AIVs copy the host step slot, including on the tail.
            cq_ready = (self.add("cq_scale_mte2_aiv", (cq_norm, "cq_scale_mte3_gm"), (
                _transfer(owner, "aiv", "mte2_aiv", "cq_scale",
                          _plane(self.cq_scale_slot_rows, CQ_SCALE_SLOT_BYTES), l2=self.l2)
                for owner in self.aivs
            )),)
        query = self.matrix(mm3, cq_ready)
        qc = query
        if quantized:
            qc = self.vector("qc_dequant", (query,), read_rows=heads * nope * qcqr_bytes,
                             params=heads * nope * FP32_BYTES if per_token else 0,
                             ops=heads * nope, write_rows=heads * nope * BF16_BYTES)
        if rope:
            # Non-dequantOpt shares one CopyInSinCos load; dequantOpt replicates
            # CopyInSinCos across mm3_blocks owner pairs alongside kv_cache's load.
            q_rope_tables = rope_tables * (mm3_blocks if dequant_opt else 1)
            self.vector("query_rope", (query,), read_rows=heads * rope * qcqr_bytes + q_rope_tables,
                        params=heads * rope * FP32_BYTES if per_token else 0,
                        ops=heads * (rope_ops + (rope if per_token else 0)),
                        write_rows=heads * rope * BF16_BYTES,
                        read_ports=tuple((q_rope_tables // 2, port) for port in rope_ports))
        absorb = self.matrix(uk[0], (qc,))
        if c.query_quant_mode:
            self.vector("query_quant", (absorb,), read_rows=heads * latent * BF16_BYTES,
                        ops=heads * latent * C8_QUANT_OPS_PER_ELEM,
                        write_rows=heads * (latent + FP32_BYTES))
        workspace_bytes = _native_workspace_bytes(
            c, self.step_rows or self.rows, split_m=self.split_m,
        )
        if c.qa_split_parts > 1:
            workspace_bytes += self.step_rows * rank * (c.qa_split_parts * FP32_BYTES - cq_bytes)
        return _Chunk(count, tuple(self.phases), workspace_bytes, stream_heads=dequant_opt)


def _physical_prolog(op: PhysicalKernelOp, spec: AttentionKernelSpec, *, arch35: bool, soc_arch: str) -> PrologContract:
    abi = op.abi_binding
    labels = (op.family, abi.implementation_id, abi.aclnn_symbol, abi.abi_id, abi.launch_path,
              *abi.device_kernel_expansion, *sorted(abi.active_feature_flags))
    for label in labels:
        lower = label.casefold()
        compact = "".join(char for char in lower if char.isalnum())
        if lower.startswith("sk_") or any(primitive in compact for primitive in _DEFERRED_PRIMITIVES):
            raise UnmodeledCapabilityError(
                capability=label, entry="mla_prolog.build_program", code="SIM_CAPABILITY_GAP_V021",
                message=f"Unsupported capability: {label} is not modeled in the current simulator",
            )
    p = (spec.prolog.value if spec.prolog.present else None)
    if p is None or spec.variant != "mla_prolog":
        raise ValueError("mla_prolog_requires_typed_prolog_parameters")
    abi = op.validate_executable_abi()
    symbol = abi.aclnn_symbol
    allowed_ids = {symbol, abi.implementation_id}
    if symbol == ABI_V3:
        allowed_ids.add(_V3_ABI_ID)
    elif symbol == ABI_MLAPO:
        allowed_ids.add("MlaPreprocess")
    if (abi.launch_path != CANN_CALL_NAMESPACE or symbol not in _SYMBOLS_BY_IMPLEMENTATION.get(abi.implementation_id, ())
            or (abi.abi_id and abi.abi_id not in allowed_ids)):
        raise ValueError(f"mla_prolog_abi_binding_mismatch:{abi.implementation_id}:{abi.aclnn_symbol}")
    if symbol == ABI_MLAPO and (arch35 or spec.query_tokens > _MLAPO_CSRC_MAX_TOKENS):
        raise ValueError("mla_preprocess_requires_arch22_supported_tokens")
    weight, cache = p.weight_quant_mode, p.kv_cache_quant_mode
    if weight not in SUPPORTED_WEIGHT_MODES | {WEIGHT_QUANT_FP8} or cache not in SUPPORTED_KV_MODES:
        raise ValueError(f"mla_prolog_unsupported_quant_modes:{weight}:{cache}")
    if not arch35 and (
        weight in {WEIGHT_QUANT_MXFP8, WEIGHT_QUANT_FP8}
        or (abi.aclnn_symbol == ABI_V4_NZ and p.do_rope)
    ):
        raise ValueError(f"mla_prolog_abi_unsupported_on_arch:{abi.aclnn_symbol}:{soc_arch}")
    if arch35 and not p.qk_rope_head_dim:
        raise ValueError("mla_prolog_arch35_requires_rotary_width")
    if spec.query_tokens < 0 or p.do_rope and not p.qk_rope_head_dim:
        raise ValueError("mla_prolog_invalid_token_or_rotary_extent")
    if p.batch_seq_fused and p.cache_mode == "paged" and spec.query_tokens and not spec.sequences:
        raise ValueError("mla_prolog_actual_seq_len_required")
    if p.dsl_d_width:
        raise ValueError("mla_prolog_native_abi_conflicts_with_dsl_geometry")
    if weight == WEIGHT_QUANT_BF16 and spec.query_dtype not in {"bf16", "bfloat16"}:
        raise ValueError(f"mla_prolog_unsupported_unquantized_dtype:{spec.query_dtype}")
    mode = {"paged": spec.kv_layout if spec.kv_layout in PAGED_CACHE_MODES else "PA_BSND",
            "contiguous": "TND" if p.batch_seq_fused else "BSND",
            "packed_latent": "PA_BSND" if arch35 else "PA_BLK_NZ"}[p.cache_mode]
    if p.draft_cache_contiguous:
        mode = "TND"
    # V4WeightNz normally wraps V3. Only an explicit DSL expansion owns
    # the four FP32 partials and narrow KvA projection of the V2 body.
    dsl = arch35 and any(name.lower() == "mla_prolog_v2" for name in abi.device_kernel_expansion)
    nz = any(port.port_name == "weight_dq" and port.storage_format in {"NZ", "FRACTAL_NZ"}
             for port in op.input_ports) or symbol == ABI_V4_NZ
    short = 0 < spec.query_tokens <= _QA_PARTIAL_LIMIT
    global_qa = (nz and weight == WEIGHT_QUANT_BF16 and p.q_lora_rank == _QA_GLOBAL_RANK
                 and _QA_PARTIAL_LIMIT < spec.query_tokens <= _QA_SPLIT_LIMIT)
    qa_parts = _QA_SPLIT_PARTS if dsl and ((not nz and short) or global_qa) else 1
    narrow_kva = nz and (short or (spec.query_tokens <= _QA_SPLIT_LIMIT and not cache))
    contract = PrologContract(
        spec.query_tokens, p.hidden_size, spec.num_q_heads, p.q_lora_rank, p.kv_lora_rank,
        p.qk_nope_head_dim, p.qk_rope_head_dim, abi.aclnn_symbol, weight, cache, p.query_quant_mode,
        mode, p.do_rope, p.batch_seq_fused, tuple(q for q, _ in spec.sequences),
        emit_query_norm_out=p.emit_query_norm_out, qa_split_parts=qa_parts,
        kva_width=(_KVA_NARROW if narrow_kva else _KVA_WIDE) if dsl else 0,
    )
    supported, reason = native_contract_supported(contract)
    if not supported:
        raise ValueError(f"mla_prolog_{reason}")
    return contract


def _leaf_totals(runs: list[tuple[LeafStageSpec, ResourceWorkTerms, int]]) -> ResourceWorkTerms:
    cube: dict[ComputePrecision, float] = {}
    for _, work, count in runs:
        for precision, amount in work.aic_flops:
            cube[precision] = cube.get(precision, 0) + amount * count
    vector = sum(work.total_aiv_ops * count for _, work, count in runs)
    return ResourceWorkTerms(
        aic_flops=tuple(sorted(cube.items())), aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=sum(work.mte1_bytes * count for _, work, count in runs),
        mte2_aic_bytes=sum(work.mte2_aic_bytes * count for _, work, count in runs),
        mte2_aiv_bytes=sum(work.mte2_aiv_bytes * count for _, work, count in runs),
        mte3_bytes=sum(work.mte3_bytes * count for _, work, count in runs),
        fixpipe_bytes=sum(work.fixpipe_bytes * count for _, work, count in runs),
        hbm_read_bytes=sum(work.hbm_read_bytes * count for _, work, count in runs),
        hbm_write_bytes=sum(work.hbm_write_bytes * count for _, work, count in runs),
        l2_bytes=sum(work.l2_bytes * count for _, work, count in runs),
    )


@dataclass(frozen=True, slots=True)
class MlaPrologLeaf:
    """Lower admitted CANN MLA prolog into the shared split-N/split-M phase graph."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        arch = (hw.microarch.value if hw.microarch.present else None)
        if spec.kind != "attention" or arch is None:
            raise ValueError("mla_prolog_requires_attention_spec_and_microarchitecture")
        arch35 = hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")
        c = _physical_prolog(op, spec, arch35=arch35, soc_arch=hw.soc_arch)
        if op.hccl_group.present:
            raise ValueError("mla_prolog_requires_rank_local_binding")
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        aics = stream.aic_core_partition or tuple(range(arch.aic_count))
        aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        split_m = uses_split_m(c)
        groups = [(c.tokens, aics, aivs)]
        if split_m:
            if len(aivs) != 2 * len(aics):
                raise ValueError("mla_prolog_split_m_requires_paired_aivs")
            groups = [(rows, (owner,), aivs[2 * index:2 * index + 2])
                      for index, (owner, rows) in enumerate(zip(aics, _parts(c.tokens, len(aics)), strict=True))]
        alignment = GM_TRANSFER_ALIGNMENT_BYTES
        scale_slot = c.per_token_quant and _dequant_opt_enabled(c)
        rates = _LeafRates.from_hardware(hw)
        reuse_cq = False
        if arch.l2_bytes and any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s):
            arch.chip_pipe_rate("l2")
            reuse_cq = True
        spans = tuple((q, kv, end - q, 0, False) for (q, kv), end in
                      zip(spec.sequences, accumulate(q for q, _ in spec.sequences), strict=True))
        branches: list[ParallelBranchSpec] = []
        runs = []
        workspace = 0
        start = 0
        active_groups = [group for group in groups if group[0]]
        concurrent_branches = len(active_groups)
        for rows, cube, vector in active_groups:
            batch = min(rows, step_batch(c))
            full, tail = divmod(rows, batch)
            chunks = (_token_chunks(spans, start, rows, batch) if spans else
                      ((batch, full, ()), (tail, int(bool(tail)), ())))
            lowers = tuple(_ChunkGraph(
                c, size, cube, vector, False, alignment, [], op.input_ports, op.output_ports,
                cq_scale_slot_rows=batch if scale_slot else 0, token_runs=addresses,
                split_m=split_m, step_rows=batch, separate_cache_planes=True,
            ).lower(count) for size, count, addresses in chunks if count)
            workspace += max(chunk.workspace_bytes for chunk in lowers)
            # A separate wave per run avoids the phase descriptor limit for ragged BSH.
            waves = []
            for chunk_id, chunk in enumerate(lowers):
                wave, totals = _leaf_wave(
                    chunk, arch, op.occurrence_key[2], rates, chunk_id,
                    reuse_cq=reuse_cq, concurrent_branches=concurrent_branches,
                )
                waves.append(wave)
                runs.extend(totals)
            branches.append(ParallelBranchSpec(f"split_{len(branches)}", op.stream_id, tile_waves=tuple(waves)))
            start += rows
        total = _leaf_totals(runs)
        miss = sum(access.miss_bytes * count for stage, _, count in runs for access in stage.hbm_accesses)
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, workspace),
            l2_hit_bytes=int(total.l2_bytes), l2_miss_bytes=miss,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        )
        cube_cut = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in total.aic_flops)
        vector_cut = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_cut = hbm_service_time(read, write, arch.hbm_rw_alpha)
        fixpipe_cut = total.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe") if total.fixpipe_bytes else 0.0
        compute_cut = max(cube_cut, vector_cut, fixpipe_cut)
        abi = op.abi_binding
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            spec.phase == "decode" and (
                abi.aclnn_symbol in V3_ABIS or (abi.aclnn_symbol == ABI_V4_NZ and (arch35 or not c.do_rope))
            ),
            op.capture_mode, "device_kernel",
        ))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX", capture,
            TheoreticalLowerBound(compute_cut, hbm_cut, 0.0, l_star_us=max(compute_cut, hbm_cut)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref or SOURCE_REF.relative_path,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "parallel_branches" if branches else "dag",
            total, lineage, stream, emitted_ports=op.output_ports, branches=tuple(branches),
            memory_delta=memory, use_c11_wave_accel=bool(branches), useful_flops=Metric.present(tuple(sorted(_logical_matrix(c).items()))),
            hbm_bus_policy="coupled_directional" if arch.l2_bytes else "l2_bypass",
        )


MLA_PROLOG_LEAF = LeafKernelDescriptor(
    FAMILY, frozenset({"attention"}), frozenset(_SYMBOLS_BY_IMPLEMENTATION),
    MlaPrologLeaf(), declared_feature_flags=frozenset({"mla_prolog_fusion"}),
    supports_periodic_waves=True, upstream_sources=(SOURCE_REF.relative_path,),
)


def _layer_rotary_dim(draft: DraftSpec, layer: int, head_dim: int) -> int:
    """Resolve per-layer GQA rotary head width, honoring ``layer_plans[layer].qk_rope_head_dim``."""
    layer_plans = draft.layer_plans
    if layer < len(layer_plans):
        plan = layer_plans[layer]
        plan_rope = plan.qk_rope_head_dim
        if plan_rope > 0:
            return min(plan_rope, head_dim)
        if plan.qk_nope_head_dim >= head_dim:
            return 0
    draft_rope = draft.qk_rope_head_dim
    return min(draft_rope, head_dim) if draft_rope > 0 else head_dim
