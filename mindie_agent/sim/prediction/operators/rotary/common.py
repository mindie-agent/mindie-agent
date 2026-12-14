# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Rotary leaf geometry and resource programs."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product

from mindie_agent.contracts.abi_registry.symbols import CANN_ENTRY_PREFIX
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate, lookup_abi_signature
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    BufferAllocation,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    RotaryParams,
    VectorNormKernelSpec,
    mrope_lane_work,
    mrope_scratch_lanes,
    partial_rotary_work,
    rotary_invocation_lanes,
    rotary_lane_work,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.triton import (
    ROTARY_TRITON_KERNELS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.physical_mechanisms import DAV_2201_PRESET

NATIVE_KIND = "InplacePartialRotaryMul"


ABI_IMPLEMENTATION = "inplace_partial_rotary_mul"


def _required_abi(name: str) -> AbiSignatureTemplate:
    signature = lookup_abi_signature(name=name)
    if signature is None:
        raise ModelingError(f"rotary_abi_signature_missing:{name}")
    return signature


ACLNN_SYMBOL = _required_abi(NATIVE_KIND).abi_id


_UB_ALIGNMENT_BYTES = 32


def _owner_partition(tokens: int, heads: int, domain: int) -> dict[str, int]:
    """Single owner-partition helper shared by declaration and execution."""
    eff_domain = max(1, int(domain))
    if tokens > 1:
        block = max(1, -(-tokens // eff_domain))
        blocks = -(-tokens // block)
        head_owners = max(1, eff_domain // blocks) if tokens <= eff_domain // 2 else 1
        head_block = -(-heads // head_owners)
        head_blocks = -(-heads // head_block)
    else:
        block = head_block = max(1, -(-(tokens * heads) // eff_domain))
        blocks = 1
        head_blocks = max(1, -(-(tokens * heads) // block))
    return {
        "block_factor": block, "block_num_bs": blocks, "block_factor_n": head_block,
        "block_num_n": head_blocks, "owners": blocks * head_blocks, "coeff_groups": head_blocks,
    }


_INT64_POSITION_BYTES = 8




_OPS_PER_TFLOP = 1e12


_FP32_BYTES = 4.0
_PARTIAL_DOUBLE_BUFFERED_PAIR = 4


IMPLEMENTATION = "rotary_position_embedding"


_UPSTREAM_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


PARTIAL_SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_host/rope_regbase_tiling_a_and_b.cpp",
        source_sha256="c460ce395d075ef4a95a7d16ed855b601cdd77c1bbeefde5d9a135e3b749191a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_kernel/rotary_position_embedding_reg_a_and_b_mixed.h",
        source_sha256="4af72e46cfdfc1be5cf4a55f4e8d10a8725ef3e38966b67b9fb9d27e9fa883ef",
    ),
)


ROTARY_MUL_ABI = "torch_npu.npu_rotary_mul"


_APPLY_SIG = _required_abi("ApplyRotaryPosEmb")


APPLY_ABIS = frozenset({"ApplyRotaryPosEmb", "torch_npu.npu_apply_rotary_pos_emb", *_APPLY_SIG.aliases, _APPLY_SIG.abi_id})


ROTARY_ACLNN_SYMBOL = _required_abi("RotaryPositionEmbedding").abi_id.removesuffix("V2")


CACHE_ABI = _required_abi("RopeWithSinCosCacheV2").abi_id


PRECOMPUTE_ABI = "precompute_rope_cos_sin_kernel"


SISO_ABI = "_triton_rope_siso"


MROPE_RECIPE = "mrope"


CACHE_ABIS = frozenset({
    CACHE_ABI, "RopeWithSinCosCache", "RopeWithSinCosCacheV2", "RoepWithSinCosCacheAICore",
})


QKV_RMSNORM_ROPE_CACHE_ABIS = frozenset({
    "QkvRmsNormRopeCache",
    f"{CANN_ENTRY_PREFIX}QkvRmsNormRopeCache",
    "qkv_rms_norm_rope_cache",
})


ROTARY_LEAF_ABIS = APPLY_ABIS | CACHE_ABIS | QKV_RMSNORM_ROPE_CACHE_ABIS | {PRECOMPUTE_ABI, SISO_ABI, ROTARY_MUL_ABI}
ROTARY_TRITON_IDS = frozenset(kernel.value for kernel in ROTARY_TRITON_KERNELS)


UPSTREAM_REVISION = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"


KERNEL_SOURCE_SHA256 = (
    "5160d08c053ba32694df0c699d31ddc9b67a26d3ae4545f4fb9d6122efc3400e"
)


TILING_SOURCE_SHA256 = (
    "851736864e5038ea3c69a204d2b79303d79c818672780fc0554533be74b56e57"
)


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision=UPSTREAM_REVISION,
        relative_path=(
            "posembedding/rotary_position_embedding/op_kernel/"
            "rotary_position_embedding.cpp"
        ),
        source_sha256=KERNEL_SOURCE_SHA256,
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision=UPSTREAM_REVISION,
        relative_path=(
            "posembedding/rotary_position_embedding/op_host/"
            "rope_regbase_tiling_base.cpp"
        ),
        source_sha256=TILING_SOURCE_SHA256,
    ),
)


def combined_rotary_shape(elements: int, tokens: int, width: int) -> tuple[int, int, int] | None:
    """Recover explicit token, head and lane axes when one coefficient row serves each token."""
    if tokens <= 0 or width <= 0:
        return None
    heads, tail = divmod(elements, tokens * width)
    return (tokens, heads, width) if heads and not tail else None


COS_SIN_TENSOR_COUNT = 2


MS_PER_SECOND = 1000.0


AIV_DRAM_SERVICE_MODE = "mte2_aiv_dram"


VECTOR_WIDTH_BYTES = 256


_MROPE_SECTIONS = ((8, 12, 12), (16, 24, 24))


_MROPE_TILING_ROTARY_BUFFERS = 5


_MROPE_TILING_ROTARY_RESERVE = 10


_HBM_READ_LATENCY_CYCLES = 200


_L2_READ_LATENCY_CYCLES = 50


_MTE2_STARTUP_CYCLES = 50


_MTE3_STARTUP_CYCLES = 40


_TRITON_HEAD_ISSUE_CYCLES = 12


_NS_PER_MS = 1_000_000


_SIMT_WARP_LANES = 32


_PA_NZ_SCATTER_BYTES = 32
_QKV_CACHE_MPMD_K_SHARE = 0.6
_QKV_CACHE_MPMD_CEIL_BIAS = 0.999999
_QKV_RMSNORM_ALU_OPS_PER_ELEM = 3
_QKV_ROPE_ALU_OPS_PER_ELEM = 4
_QKV_QUANT_ALU_OPS_PER_ELEM = 3
_QKV_CACHE_UB_RESERVED_BYTES = 1024
_QKV_CACHE_GAMMA_COUNT = 2
_QKV_CACHE_QUANT_PARAM_PLANES = 2
_QKV_CACHE_MIN_KV_CORES = 2
_QKV_CACHE_PA_NZ_RANK = 4
_QKV_CACHE_INT8_BYTES = 1


def _check_deferred_primitive(*selectors: str) -> None:
    for selector in selectors:
        compact = "".join(char for char in selector.lower() if char.isalnum())
        if any(primitive in compact for primitive in ("updatablegraph", "load3d", "nddma")):
            raise UnmodeledCapabilityError(
                capability=selector, entry="rotary", code="SIM_CAPABILITY_GAP_V021",
                message=f"Unsupported capability: {selector} is not modeled in the current simulator",
            )


_QUERY_NAMES = ("query", "q", "query_in", "query_in_gm_ptr", "x", "input", "output")
_KEY_NAMES = ("key", "k", "key_in", "key_in_gm_ptr")
_QKV_NAMES = ("qkv", "in_qkv", "x", "input")
_COS_NAMES = ("cos", "cosine", "cos_gm_ptr")
_SIN_NAMES = ("sin", "sine", "sin_gm_ptr")
_COEFFICIENT_NAMES = ("cos_sin_cache", "cos_sin", "cos_sin_table", "cos_sin_cache_gm_ptr", "cos_sin_ptr", "cache")
_POSITION_NAMES = ("positions", "position_ids", "pos_ptr", "positions_ptr", "positions_gm_ptr", "index", "slot_mapping")
_QUERY_OUTPUT_NAMES = ("out_q", "query", "q", "q_out", "query_out", "query_out_gm_ptr", "y", "output", "out", "cos_sin_table")
_KEY_OUTPUT_NAMES = ("out_k", "key", "k", "k_out", "key_out", "key_out_gm_ptr")
_K_CACHE_NAMES = ("k_cache", "key_cache")
_V_CACHE_NAMES = ("v_cache", "value_cache")
_GAMMA_Q_NAMES = ("gamma_q", "q_weight", "q_norm_weight")
_GAMMA_K_NAMES = ("gamma_k", "k_weight", "k_norm_weight")
_K_SCALE_NAMES = ("k_scale", "k_cache_scale", "v_scale", "v_cache_scale")


def _rotary_port(ports: tuple[TensorPortContract, ...], names: tuple[str, ...]) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _rotary_input(op: PhysicalKernelOp, names: tuple[str, ...]) -> TensorPortContract | PhysicalTensorLayout | None:
    port = _rotary_port(op.input_ports, names)
    if port.present:
        return next(item for item in op.input_ports if item.port_name == port.value.value)
    return next((layout for layout in op.inputs if layout.name.rsplit(".", 1)[-1] in names), None)


def _rotary_output(op: PhysicalKernelOp, names: tuple[str, ...]) -> TensorPortContract | PhysicalTensorLayout | None:
    port = _rotary_port(op.output_ports, names)
    if port.present:
        return next(item for item in op.output_ports if item.port_name == port.value.value)
    return next((layout for layout in op.outputs if layout.name.rsplit(".", 1)[-1] in names), None)


def _is_membase_soc(hw: ResolvedHardwareEnv) -> bool:
    return hw.arch_preset == DAV_2201_PRESET or (not hw.arch_preset and hw.soc_arch in {"A2", "A3"})


class RotaryPhysics:
    """AIV loads, rotates and stores independent token/head slices."""

    __slots__ = ()

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        _check_deferred_primitive(abi.implementation_id, abi.aclnn_symbol, *abi.device_kernel_expansion)
        spec = op.spec
        if spec.kind != "vector_norm":
            raise ValueError("rotary_requires_vector_norm_spec")
        if spec.triton_program.present:
            return evaluate_triton_program(spec.triton_program.value, hw, op=op)
        if abi.implementation_id in ROTARY_TRITON_IDS:
            return evaluate_triton_program(triton_program_for_op(op), hw, op=op)
        if not hw.microarch.present:
            raise ValueError("rotary_requires_aiv_microarchitecture")
        arch = hw.microarch.value
        overlap = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        ))
        if (abi.implementation_id in QKV_RMSNORM_ROPE_CACHE_ABIS
                or abi.aclnn_symbol in QKV_RMSNORM_ROPE_CACHE_ABIS):
            return _build_qkv_rmsnorm_rope_cache_program(op, spec, hw, arch, overlap, capture)
        invocation = _rotary_invocation(op, spec)

        triton = abi.launch_path == "triton"
        cache = None if triton else _mrope_cache(op, spec, invocation)
        if cache is not None:
            return _build_mrope_program(op, hw, arch, invocation, cache, overlap, capture, spec.rotary.value.head_dim)

        tokens, heads = invocation.tokens, invocation.heads
        cores = overlap.aiv_core_partition or tuple(range(arch.aiv_count))
        mixed_partial = invocation.partial_inplace and all(
            row == invocation.width * _FP32_BYTES for row in invocation.coefficient_rows
        )
        membase = _is_membase_soc(hw)
        # On A2/A3 membase, InplacePartialRotaryMul and RotaryPositionEmbedding split
        # strictly along tokens min(T, aiv); only A5 regbase splits across heads.
        token_only = invocation.dual or triton or membase
        balanced_token_split = token_only and membase
        part = _owner_partition(tokens, 1 if token_only else heads, len(cores))
        cycle_ms = MS_PER_SECOND / arch.nominal_clock_hz if arch.nominal_clock_hz else 0.0
        simt_rate = (hw.primitive_band("P11_simt", "simt_warp_instructions_per_s_per_aiv").value_or(0.0)
                     if invocation.precompute else 0.0)
        simt_launch = hw.primitive_band("P11_simt", "simt_launch_ns").value_or(0.0) / _NS_PER_MS if simt_rate else 0.0
        input_row, output_row = invocation.input_row_bytes, invocation.output_row_bytes
        sector = arch.l2_sector_bytes
        coeff_row = sum(invocation.coefficient_rows)
        coeff_aligned = sum(max(invocation.cache_sections * sector, _round_up(row, sector))
                            for row in invocation.coefficient_rows)
        coeff_ub = sum(_round_up(row, _UB_ALIGNMENT_BYTES) for row in invocation.coefficient_rows)
        coeff_ub += _round_up(invocation.position_row_bytes, _UB_ALIGNMENT_BYTES)
        data_ub = _round_up(input_row, _UB_ALIGNMENT_BYTES) + _round_up(output_row, _UB_ALIGNMENT_BYTES)
        if invocation.dual:
            # Q and K use the same input and output queues. The cache kernel
            # also holds FP32 cast and rotate-half buffers in UB.
            data_ub *= 2
            if invocation.indexed:
                data_ub += math.ceil(2 * invocation.width * _FP32_BYTES)
        coeff_bytes = tokens * (coeff_aligned if invocation.indexed else coeff_row)
        l2_rate = arch.chip_pipe_rate("l2") if any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s) else None
        # Reserve cache reuse for environments that expose an executable L2 pipe.
        coeff_reuse = l2_rate is not None and coeff_bytes <= arch.l2_bytes * arch.l2_effective_fraction
        precision: ComputePrecision = operator_choice(spec.compute_dtype, ("fp16", "bf16", "fp32"))
        vector_peak = dict(hw.vector_peaks_tflops)[precision] if tokens else 0.0
        load_caps, store_caps = _stage_caps(hw)
        gather_rate = hw.gather_cold_bw(invocation.coefficient_rows[0], scatter=False).value_or(0.0) if invocation.indexed else 0.0
        gather_caps = load_caps
        if gather_rate:
            read_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(0.0)
            gather_caps = (PipeCapTerm(
                "hbm_r", min(gather_rate, read_rate or gather_rate) / MS_PER_SECOND, rate_scope="chip_total",
            ),)
        load_flag = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0)
        store_flag = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
        # Launch/issue pacing (including first_issue_ms) is owned solely by the runtime queue.
        launch_floor = next((ms for role, ms in arch.invocation_floors_ms if role == "vector"), 0.0) if tokens else 0.0

        inputs, outputs = op.input_ports, op.output_ports
        query_port, key_port = _rotary_port(inputs, _QUERY_NAMES), _rotary_port(inputs, _KEY_NAMES)
        query_out, key_out = _rotary_port(outputs, _QUERY_OUTPUT_NAMES), _rotary_port(outputs, _KEY_OUTPUT_NAMES)
        if not query_out.present and len(outputs) == 1:
            query_out = Slot.of(PortName(outputs[0].port_name))
        cache_port = _rotary_port(inputs, _COEFFICIENT_NAMES)
        position_port = _rotary_port(inputs, _POSITION_NAMES)
        cos = _rotary_port(inputs, _COS_NAMES)
        sin = _rotary_port(inputs, _SIN_NAMES)
        coefficient_ports = (cos if cos.present else cache_port, sin if sin.present else cache_port)
        stages, edges = [], []
        reads = writes = hits = mte2 = flops = ub_peak = 0
        if tokens:
            die = op.occurrence_key[2]
            if balanced_token_split:
                active_owners = min(tokens, len(cores))
                per_owner, extra = divmod(tokens, max(active_owners, 1))
                token_block = per_owner + int(extra > 0)
                head_block = heads
                slices = [
                    (per_owner + int(idx < extra), heads, 0)
                    for idx in range(active_owners)
                ]
            else:
                token_block = part["block_factor"] if tokens > 1 else 1
                head_block = heads if token_only else part["block_factor_n"]
                slices = [
                    (min(tokens - t_start, token_block), min(heads - h_start, head_block), h_start)
                    for t_start, h_start in product(range(0, tokens, token_block), range(0, heads, head_block))
                ]
            for owner_idx, (owner_tokens, owner_heads, head_start) in enumerate(slices):
                owner = cores[owner_idx]
                rows = owner_tokens * owner_heads
                activation = rows * input_row
                output = rows * output_row
                positions = owner_tokens * invocation.position_row_bytes
                coefficient_copies = owner_tokens
                coeff_service = owner_tokens * (coeff_aligned if invocation.indexed else coeff_row)
                hit = coeff_service if head_start and coeff_reuse else 0
                # Position IDs are contiguous; cache rows can start at unrelated addresses.
                position_service = _round_up(positions, sector)
                coeff_miss = coeff_service - hit + position_service
                tile_rows = (arch.ub_bytes - coeff_ub) // data_ub
                if tile_rows < 1:
                    raise ValueError("rotary_row_exceeds_ub")
                tiles = owner_tokens * (-(-owner_heads // tile_rows))
                ub = coeff_ub + min(owner_heads, tile_rows) * data_ub
                if mixed_partial:
                    tiles, ub, coefficient_copies = _partial_tiles(
                        arch.ub_bytes, invocation.width, token_block, head_block, owner_tokens, owner_heads,
                        membase=membase, single_shared=tokens == 1 and heads > 1,
                    )
                    coeff_service = coefficient_copies * coeff_row
                    coeff_miss = coeff_service - hit + position_service
                if invocation.dual:
                    # BAB ApplyRotaryPosEmb assigns full tokens and stages a
                    # token/head tile per queue. Cached RoPE gathers per token.
                    width = max(invocation.q_heads, invocation.k_heads)
                    if invocation.indexed:
                        q_tiles = -(-invocation.q_heads // tile_rows)
                        k_tiles = -(-invocation.k_heads // tile_rows)
                        tiles = owner_tokens * (q_tiles + k_tiles)
                        coefficient_copies = tiles
                        coeff_service = tiles * sum(
                            max(invocation.cache_sections * sector, _round_up(coeff, sector))
                            for coeff in invocation.coefficient_rows
                        )
                        positions = tiles * COS_SIN_TENSOR_COUNT * invocation.position_row_bytes
                        position_service = _round_up(positions, sector)
                        coeff_miss = coeff_service + position_service
                    else:
                        tiles = sum(-(-owner_tokens * count // tile_rows)
                                    for count in (invocation.q_heads, invocation.k_heads))
                    ub = coeff_ub + min(owner_tokens * width, tile_rows) * data_ub
                load_id, compute_id, store_id = f"load_{owner}", f"rotate_{owner}", f"store_{owner}"
                alloc = BufferAllocation(f"rotary_ub_{owner}", "ub", ub, (owner,), lifetime="invocation")

                coeff_accesses: list[DirectionalHbmAccess] = []
                for row, operand in zip(
                    invocation.coefficient_rows, coefficient_ports[:len(invocation.coefficient_rows)], strict=True,
                ):
                    logical = coefficient_copies * row
                    aligned = (coefficient_copies * max(invocation.cache_sections * sector, _round_up(row, sector))
                               if invocation.indexed else logical)
                    misses = 0 if hit else aligned
                    coeff_accesses.append(DirectionalHbmAccess(
                        die, "read", logical, aligned, aligned - misses, misses, sector, misses, "mte2_aiv",
                        operand_port=operand,
                    ))
                if positions:
                    coeff_accesses.append(_mrope_access(die, positions, position_service, sector, operand_port=position_port))
                head_rows = ((owner_tokens * invocation.q_heads, query_port), (owner_tokens * invocation.k_heads, key_port)
                             ) if invocation.dual else ((rows, query_port),)
                activation_accesses = tuple(_mrope_access(die, count * input_row, count * input_row, sector, operand_port=operand)
                                            for count, operand in head_rows if count and input_row)
                output_rows = ((owner_tokens * invocation.q_heads, query_out), (owner_tokens * invocation.k_heads, key_out)
                               ) if invocation.dual else ((rows, query_out),)
                output_accesses = tuple(_mrope_access(die, count * output_row, count * output_row, sector,
                                                      write=True, operand_port=operand)
                                        for count, operand in output_rows if count and output_row)
                gather_id = f"gather_{owner}" if invocation.indexed else load_id
                gather_ms = 0.0
                if triton:
                    reads_on_path = 1 + invocation.cache_sections * int(invocation.indexed)
                    gather_ms = (_MTE2_STARTUP_CYCLES + reads_on_path * _HBM_READ_LATENCY_CYCLES
                                 + owner_tokens * invocation.cache_sections) * cycle_ms
                elif invocation.dual and invocation.indexed:
                    gather_ms = tiles * invocation.cache_sections * load_flag / _NS_PER_MS
                stages.append(LeafStageSpec(
                    gather_id, allocations=(alloc,), stream_id=op.stream_id,
                    hbm_accesses=tuple(coeff_accesses) if invocation.indexed else (*coeff_accesses, *activation_accesses),
                    placement=(PipePlacement("mte2_aiv", (owner,)),),
                    caps=gather_caps if invocation.indexed else load_caps,
                    latency_ms=gather_ms,
                ))
                if invocation.indexed and activation:
                    stages.append(LeafStageSpec(
                        load_id, stream_id=op.stream_id, hbm_accesses=activation_accesses,
                        placement=(PipePlacement("mte2_aiv", (owner,)),), caps=load_caps,
                    ))
                    edges.append(SyncEdge(gather_id, load_id))
                if hit:
                    first = cores[owner_idx - head_start // head_block]
                    prefix = "gather" if invocation.indexed else "load"
                    edges.append(SyncEdge(f"{prefix}_{first}", gather_id))

                predecessor = load_id if activation else gather_id
                ops, compute_caps = _vector_work(hw, invocation, precision, rows, owner_tokens, vector_peak, simt_rate)
                scalar_ms = rows * _TRITON_HEAD_ISSUE_CYCLES * cycle_ms if triton else 0.0
                stages.append(LeafStageSpec(
                    compute_id, ResourceWorkTerms(aiv_ops_by_dtype=((precision, ops),)),
                    latency_ms=tiles * load_flag / _NS_PER_MS + scalar_ms, stream_id=op.stream_id,
                    placement=(PipePlacement("aiv", (owner,)),), caps=compute_caps,
                ))
                edges.append(SyncEdge(predecessor, compute_id))
                stages.append(LeafStageSpec(
                    store_id, latency_ms=tiles * store_flag / _NS_PER_MS
                    + (_MTE3_STARTUP_CYCLES * cycle_ms if triton else 0.0), stream_id=op.stream_id,
                    allocations=(BufferAllocation(alloc.name, "ub", ub, (owner,), "release"),),
                    hbm_accesses=output_accesses,
                    placement=(PipePlacement("mte3", (owner,)),), caps=store_caps,
                ))
                edges.append(SyncEdge(compute_id, store_id))
                reads += activation + coeff_miss
                writes += output
                hits += hit
                mte2 += activation + coeff_service + position_service
                flops += ops
                ub_peak = max(ub_peak, ub)

        work = ResourceWorkTerms(
            aiv_ops_by_dtype=((precision, flops),) if flops else (),
            mte2_aiv_bytes=mte2, mte3_bytes=writes, hbm_read_bytes=reads,
            hbm_write_bytes=writes, l2_bytes=hits,
        )
        memory = MemoryFootprintDelta(
            ub_peak_bytes=ub_peak, l2_working_set_bytes=coeff_bytes if coeff_reuse else 0,
            l2_hit_bytes=hits, l2_miss_bytes=reads + writes,
            hbm_read_bytes=reads, hbm_write_bytes=writes,
        )
        bound = _lower_bound(arch, work, memory, vector_peak, l2_rate, launch_floor)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        floor = LowerBoundFloor(
            minimum_ms=max(launch_floor, bound.hbm_floor_us / MS_PER_SECOND),
            setup_ms=simt_launch if tokens else 0.0,
            provenance="hardware_invocation" if launch_floor else "none",
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, overlap,
            emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
            floor=floor, memory_delta=memory,
        )


@dataclass(frozen=True, slots=True)
class _RotaryInvocation:
    tokens: int
    heads: int
    width: int
    input_row_bytes: int
    output_row_bytes: int
    coefficient_rows: tuple[int, ...]
    interleaved: bool = False
    position_row_bytes: int = 0
    precompute: bool = False
    q_heads: int = 0
    k_heads: int = 0
    casts_per_element: int = 0
    cache_sections: int = 1
    partial_inplace: bool = False

    @property
    def dual(self) -> bool:
        return self.k_heads > 0

    @property
    def indexed(self) -> bool:
        return self.position_row_bytes > 0


def _rotary_params(spec: VectorNormKernelSpec) -> RotaryParams:
    if not spec.rotary.present or spec.variant not in {"rotary_embedding", "inplace_partial_rotary_mul"}:
        raise ValueError("rotary_requires_rotary_params")
    rotary = spec.rotary.value
    heads, width = rotary.num_heads, rotary.rotary_width
    if (heads < 1 or spec.rows < 0 or not 0 < rotary.rotary_dim <= rotary.head_dim
            or not 0 < width <= rotary.rotary_dim or rotary.rotary_dim % 2 or width % 2):
        raise ValueError("rotary_invalid_token_head_geometry")
    if rotary.partial_inplace != (spec.variant == "inplace_partial_rotary_mul"):
        raise ValueError("rotary_variant_does_not_match_inplace_contract")
    return rotary


def _position_row_bytes(op: PhysicalKernelOp, tokens: int, *, required: bool) -> int:
    position = _rotary_input(op, _POSITION_NAMES)
    if position is None:
        return _INT64_POSITION_BYTES if required else 0  # The cache ABIs use int64 position IDs.
    if not tokens:
        return 0
    elements = math.prod(position.logical_shape)
    axes, remainder = divmod(elements, tokens)
    if remainder or axes < 1:
        raise ValueError("rotary_invalid_position_geometry")
    return math.ceil(axes * dtype_bytes(position.dtype))


def _rotary_invocation(op: PhysicalKernelOp, spec: VectorNormKernelSpec) -> _RotaryInvocation:
    abi = op.abi_binding
    impl, symbol = abi.implementation_id, abi.aclnn_symbol
    if impl == symbol == PRECOMPUTE_ABI and abi.launch_path == "triton":
        width = spec.rotary.value.rotary_width if spec.rotary.present else spec.width
        if spec.rows < 0 or width < 2 or width % 2 or (spec.rotary.present and spec.rotary.value.partial_inplace):
            raise ValueError("rotary_invalid_token_head_geometry")
        positions = _position_row_bytes(op, spec.rows, required=True)
        output = math.ceil(width * dtype_bytes(spec.output_dtype))
        coeff = _cache_row_bytes(op, width, spec.input_dtype)
        return _RotaryInvocation(
            spec.rows, 1, width, 0, output, (coeff,), position_row_bytes=positions,
            precompute=True, casts_per_element=int(coeff != output),
        )

    rotary = _rotary_params(spec)
    if impl in CACHE_ABIS and symbol in CACHE_ABIS and abi.launch_path != "triton":
        route = CACHE_ABI
    elif impl in APPLY_ABIS and symbol in APPLY_ABIS and abi.launch_path != "triton":
        route = "apply_qk"
    elif impl == symbol == SISO_ABI and abi.launch_path == "triton":
        route = impl
    elif ((impl, symbol) == (IMPLEMENTATION, ROTARY_ACLNN_SYMBOL)
          or (impl == symbol == ROTARY_MUL_ABI and abi.launch_path == "torch_npu")):
        route = IMPLEMENTATION
    elif (impl, symbol) == (ABI_IMPLEMENTATION, ACLNN_SYMBOL):
        route = ABI_IMPLEMENTATION
    else:
        raise ValueError(f"rotary_abi_does_not_match_variant:{impl}:{spec.variant}")
    if rotary.partial_inplace != (route == ABI_IMPLEMENTATION):
        raise ValueError(f"rotary_abi_does_not_match_variant:{impl}:{spec.variant}")

    width = rotary.rotary_width
    heads = rotary.num_heads
    tokens = rotary.token_rows(spec.rows, spec.width, route)

    input_width = width if route in {ABI_IMPLEMENTATION, SISO_ABI} else rotary.head_dim
    input_row = math.ceil(input_width * dtype_bytes(spec.input_dtype))
    output_row = math.ceil(input_width * dtype_bytes(spec.output_dtype))
    cache = route in {CACHE_ABI, SISO_ABI}
    positions = _position_row_bytes(op, tokens, required=route == CACHE_ABI) if cache else 0
    coeff_rows = _coefficient_rows(op, width, rotary.coefficient_dtype, single_cache=cache)
    mixed_fp32_coeff = all(row == math.ceil(width * _FP32_BYTES) for row in coeff_rows)
    key = _rotary_input(op, _KEY_NAMES)
    if route == "apply_qk" or (route == CACHE_ABI and key is not None):
        k_heads = heads
        if tokens and key is not None:
            k_heads, remainder = divmod(math.prod(key.logical_shape), tokens * rotary.head_dim)
            if not k_heads or remainder:
                raise ValueError("rotary_invalid_key_head_geometry")
        sections = 1
        if cache:
            # Three/four position planes select disjoint cache bands. Keep
            # separate alignment for cosine and sine source spans.
            position = _rotary_input(op, _POSITION_NAMES)
            if position is not None and tokens:
                sections = math.prod(position.logical_shape) // tokens
            coeff_rows = (coeff_rows[0] // COS_SIN_TENSOR_COUNT,) * COS_SIN_TENSOR_COUNT
        casts = int(dtype_bytes(spec.input_dtype) != dtype_bytes(spec.compute_dtype))
        casts += int(dtype_bytes(spec.output_dtype) != dtype_bytes(spec.compute_dtype))
        return _RotaryInvocation(
            tokens, heads + k_heads, width, input_row, output_row, coeff_rows, rotary.interleaved,
            position_row_bytes=positions, q_heads=heads, k_heads=k_heads, casts_per_element=casts,
            cache_sections=sections,
        )
    compute_bytes = _FP32_BYTES if mixed_fp32_coeff else dtype_bytes(spec.compute_dtype)
    casts = (int(dtype_bytes(spec.input_dtype) != compute_bytes)
             + int(dtype_bytes(spec.output_dtype) != compute_bytes)) if route in {IMPLEMENTATION, SISO_ABI, ABI_IMPLEMENTATION} else 0
    return _RotaryInvocation(
        tokens, heads, width, input_row, output_row, coeff_rows, rotary.interleaved,
        position_row_bytes=positions, casts_per_element=casts, partial_inplace=rotary.partial_inplace,
    )


def _cache_row_bytes(op: PhysicalKernelOp, width: int, default_dtype: str) -> int:
    cache = _rotary_input(op, _COEFFICIENT_NAMES)
    return math.ceil(width * dtype_bytes(cache.dtype if cache is not None else default_dtype))


def _coefficient_rows(
    op: PhysicalKernelOp, width: int, default_dtype: str, *, single_cache: bool,
) -> tuple[int, ...]:
    if single_cache:
        return (_cache_row_bytes(op, width, default_dtype),)
    cache = _rotary_input(op, _COEFFICIENT_NAMES)
    cos = _rotary_input(op, _COS_NAMES) or cache
    sin = _rotary_input(op, _SIN_NAMES) or cache
    cos_bytes = math.ceil(width * dtype_bytes(cos.dtype if cos is not None else default_dtype))
    sin_bytes = math.ceil(width * dtype_bytes(sin.dtype if sin is not None else default_dtype))
    return (cos_bytes, sin_bytes)


def _round_up(amount: int, unit: int) -> int:
    return -(-amount // unit) * unit


@dataclass(frozen=True, slots=True)
class _MRopeCache:
    sections: tuple[int, int, int]
    position_bytes: int
    coefficient_bytes: int
    heads: tuple[int, int]

    def spans(self) -> tuple[tuple[int, int], ...]:
        """Byte offset and length of the three sections within either plane."""
        sizes = tuple(section * self.coefficient_bytes for section in self.sections)
        return tuple((sum(sizes[:axis]), size) for axis, size in enumerate(sizes))


def _mrope_cache(
    op: PhysicalKernelOp, spec: VectorNormKernelSpec, invocation: _RotaryInvocation,
) -> _MRopeCache | None:
    abi = op.abi_binding
    position = _rotary_input(op, _POSITION_NAMES)
    if not spec.rotary.present:
        return None
    rotary = spec.rotary.value
    explicit = rotary.mrope.present
    sections = rotary.section_widths() or next(
        (sizes for sizes in _MROPE_SECTIONS if sum(sizes) * COS_SIN_TENSOR_COUNT == invocation.width), (),
    )
    # Shape-only callers of the existing mrope recipe may carry the generic
    # rotary ABI tag. Recover the Q/K pair and the default CANN cache layout.
    if ((abi.implementation_id, abi.aclnn_symbol) == (IMPLEMENTATION, ROTARY_ACLNN_SYMBOL)
            and abi.binding_origin == "caller" and op.source_logical_ids == (MROPE_RECIPE,)
            and not (op.inputs or op.outputs) and sections):
        return _MRopeCache((sections[0], sections[1], sections[2]), _INT64_POSITION_BYTES, math.ceil(dtype_bytes(spec.input_dtype)),
                           (invocation.heads, invocation.heads))
    if len(sections) != len(_MROPE_SECTIONS[0]):
        return None
    if (abi.implementation_id not in CACHE_ABIS or not invocation.dual or position is None
            or position.logical_shape != (len(sections), invocation.tokens)):
        if explicit:
            raise ValueError("rotary_invalid_mrope_position_planes")
        return None
    # Earlier physical callers can describe indexed rotary without binding
    # the cache table or section lengths.
    if not explicit and _rotary_input(op, _COEFFICIENT_NAMES) is None:
        return None
    return _MRopeCache((sections[0], sections[1], sections[2]), math.ceil(dtype_bytes(position.dtype)),
                       _cache_row_bytes(op, 1, rotary.coefficient_dtype),
                       (invocation.q_heads, invocation.k_heads))


def _mrope_access(
    die: int, logical: int, aligned: int, sector: int, *,
    write: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT,
) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(
        die, "write" if write else "read", logical, aligned, 0, aligned, sector, aligned,
        "mte3" if write else "mte2_aiv", operand_port=operand_port,
    )


def _mrope_coefficient_accesses(
    cache: _MRopeCache, width: int, sector: int, gathers: int, die: int, plane: int, operand_port: Slot[PortName],
) -> tuple[DirectionalHbmAccess, ...]:
    # DataCopyPad selects a contiguous interval of a different position row
    # for each axis, at the same cumulative offset for cosine and sine.
    stride = width * cache.coefficient_bytes
    plane_offset = plane * stride // COS_SIN_TENSOR_COUNT
    row_alignment = math.gcd(stride, sector)
    return tuple(
        _mrope_access(die, gathers * size,
                      gathers * _round_up((plane_offset + offset) % row_alignment + size, sector), sector,
                      operand_port=operand_port)
        for offset, size in cache.spans()
    )


def _mrope_vector_work(
    head_rows: int, gathers: int, tiles: int, scratch_lanes: int, cache: _MRopeCache,
    inv: _RotaryInvocation, *, reg_pairs: bool, query: bool, head_dim: int,
) -> tuple[int, int]:
    # NeoX copies both halves, applies the sign vector and rotates in FP32.
    # The paired path uses DeInterleave / Interleave on register-based AIVs,
    # and GatherMask / Gather around the same half rotation on earlier AIVs.
    width = inv.width
    casts = int(inv.input_row_bytes != head_dim * _FP32_BYTES) + int(inv.output_row_bytes != head_dim * _FP32_BYTES)
    ops = mrope_lane_work(
        head_rows, width, casts, gathers, scratch_lanes, interleaved=inv.interleaved,
        register_pairs=reg_pairs, coefficient_cast=cache.coefficient_bytes != _FP32_BYTES,
        sign_tiles=tiles if query and not reg_pairs else 0,
    )
    fp32_row = width * int(_FP32_BYTES)
    # Slice copy, output assembly, two coefficient broadcasts and the
    # half swap or paired permutation. All reside in UB.
    copies = head_rows * (width * inv.input_row_bytes // head_dim + inv.output_row_bytes)
    copies += head_rows * fp32_row * (COS_SIN_TENSOR_COUNT + int(not reg_pairs) + int(inv.interleaved and not reg_pairs))
    copies += gathers * COS_SIN_TENSOR_COUNT * (scratch_lanes * cache.coefficient_bytes + fp32_row // 2)
    return ops, copies


def _build_mrope_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    inv: _RotaryInvocation, cache: _MRopeCache, overlap: StreamOverlapContract, capture: CaptureEligibility, head_dim: int,
) -> LeafExecutionProgram:
    abi = op.abi_binding
    tokens, width = inv.tokens, inv.width
    cores = overlap.aiv_core_partition or tuple(range(arch.aiv_count))
    owners = min(tokens, len(cores))
    per_owner, extra = divmod(tokens, max(owners, 1))
    fixed_ub = int(width * _MROPE_TILING_ROTARY_RESERVE * _FP32_BYTES)
    row_ub = int((width * (_MROPE_TILING_ROTARY_BUFFERS + inv.interleaved) + 2 * head_dim) * _FP32_BYTES)
    ub_rows = (arch.ub_bytes - fixed_ub) // row_ub
    if owners and ub_rows < 1:
        raise ValueError("rotary_row_exceeds_ub")

    launch_floor = next((ms for role, ms in arch.invocation_floors_ms if role == "vector"), 0.0) if owners else 0.0
    cycle_ms = MS_PER_SECOND / arch.nominal_clock_hz if arch.nominal_clock_hz else 0.0
    load_caps, store_caps = _stage_caps(hw)
    peak = dict(hw.vector_peaks_tflops)["fp32"]
    nominal = peak * _OPS_PER_TFLOP / arch.aiv_count
    measured = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0)
    vec_cap = PipeCapTerm("aiv", min(nominal, measured or nominal) / MS_PER_SECOND, rate_scope="per_aiv")
    flag = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    load_flag = (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag)) / 1e6
    store_flag = (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag)) / 1e6
    flag_ms = flag / 1e6
    rates = dict(arch.pipe_rates_per_s)
    copy_outputs = abi.aclnn_symbol in {CACHE_ABI, ROTARY_ACLNN_SYMBOL}
    reg_pairs = inv.interleaved and "reg_shuffle_lanes" in rates
    # The third section copies directly; the first two merge through scratch
    # for 16-bit storage and for non-aligned FP32 section lengths.
    spans = cache.spans()
    padded = tuple((offset % _UB_ALIGNMENT_BYTES, size) for offset, size in spans)
    dma_bytes = sum(_round_up(prefix + size, _UB_ALIGNMENT_BYTES) for prefix, size in padded)
    scratch = tuple(prefix + size for prefix, size in padded[:-1]
                    if cache.coefficient_bytes != _FP32_BYTES or size % _UB_ALIGNMENT_BYTES)
    scratch_lanes = mrope_scratch_lanes(cache.sections, cache.coefficient_bytes, _UB_ALIGNMENT_BYTES)
    gather_waits = len(scratch) or 1
    gather_ms = ((len(cache.sections) * _MTE2_STARTUP_CYCLES + gather_waits * _HBM_READ_LATENCY_CYCLES) * cycle_ms
                 + gather_waits * (load_flag + flag_ms))
    mte2_dram_rate = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == AIV_DRAM_SERVICE_MODE), 0.0)
    if mte2_dram_rate:
        load_caps += (PipeCapTerm("mte2_aiv", mte2_dram_rate / (arch.aiv_count * MS_PER_SECOND),
                                  rate_scope="per_aiv"),)
    sector = arch.l2_sector_bytes
    die = op.occurrence_key[2]
    stages, edges = [], []
    reads = writes = mte2 = mte3 = hits = flops = ub_peak = ub_copy_bytes = token_start = 0
    stores: dict[str, list[str]] = {"q": [], "k": []}
    inputs = {"q": _rotary_port(op.input_ports, _QUERY_NAMES), "k": _rotary_port(op.input_ports, _KEY_NAMES)}
    outputs = {"q": _rotary_port(op.output_ports, _QUERY_OUTPUT_NAMES), "k": _rotary_port(op.output_ports, _KEY_OUTPUT_NAMES)}
    cache_port = _rotary_port(op.input_ports, _COEFFICIENT_NAMES)
    position_port = _rotary_port(op.input_ports, _POSITION_NAMES)
    for i, owner in enumerate(cores[:owners]):
        count = per_owner + (i < extra)
        max_heads = max(cache.heads)
        token_tile = ub_rows // max_heads
        tile_rows = min(count, token_tile) * max_heads if token_tile else ub_rows
        ub = fixed_ub + tile_rows * row_ub
        ub_peak = max(ub_peak, ub)
        allocation = BufferAllocation(f"mrope_ub_{owner}", "ub", ub, (owner,), lifetime="invocation")
        positions_hbm = sum(
            _round_up(((axis * tokens + token_start) * cache.position_bytes) % sector
                      + count * cache.position_bytes, sector)
            for axis in range(len(cache.sections))
        )
        token_start += count
        previous = ""

        def append(stage: LeafStageSpec) -> None:
            nonlocal previous
            if previous:
                edges.append(SyncEdge(previous, stage.stage_id))
            stages.append(stage)
            previous = stage.stage_id

        for label, heads in zip(("q", "k"), cache.heads, strict=True):
            head_tiles = 1 if token_tile else -(-heads // ub_rows)
            tiles = -(-count // token_tile) if token_tile else count * head_tiles
            gathers = count * head_tiles
            rows = count * heads
            activation, output = rows * inv.input_row_bytes, rows * inv.output_row_bytes
            suffix = f"{label}_{owner}"
            append(LeafStageSpec(
                f"load_{suffix}", latency_ms=tiles * (_MTE2_STARTUP_CYCLES * cycle_ms + load_flag)
                + (tiles * flag_ms if label == "k" else 0.0),
                stream_id=op.stream_id, allocations=(allocation,) if label == "q" else (),
                hbm_accesses=(_mrope_access(die, activation, activation, sector, operand_port=inputs[label]),),
                placement=(PipePlacement("mte2_aiv", (owner,)),), caps=load_caps,
            ))
            for plane, name in enumerate(("cos", "sin")):
                # CANN GetValue reads the axis-major position IDs on PIPE_S.
                # Charge their cold sectors once, then the repeated reads of
                # the same IDs at the on-chip latency.
                cold = positions_hbm if label == "q" and plane == 0 else 0
                positions = gathers * len(cache.sections)
                misses = min(positions, cold // sector)
                scalar_cycles = misses * _HBM_READ_LATENCY_CYCLES + (positions - misses) * _L2_READ_LATENCY_CYCLES
                append(LeafStageSpec(
                    f"{name}_positions_{suffix}", ResourceWorkTerms(hbm_read_bytes=cold),
                    latency_ms=scalar_cycles * cycle_ms, stream_id=op.stream_id,
                    hbm_accesses=(_mrope_access(die, cold, cold, sector, operand_port=position_port),)
                    if cold and position_port.present else (),
                ))
                accesses = _mrope_coefficient_accesses(cache, width, sector, gathers, die, plane, cache_port)
                amount = sum(access.aligned_bytes for access in accesses)
                # VToMTE2 / MTE2ToV guard the scratch copies that merge
                # the section spans. Both Q and K repeat cosine and sine.
                append(LeafStageSpec(
                    f"{name}_gather_{suffix}", ResourceWorkTerms(mte2_aiv_bytes=gathers * dma_bytes),
                    latency_ms=gathers * gather_ms,
                    stream_id=op.stream_id, hbm_accesses=accesses,
                    placement=(PipePlacement("mte2_aiv", (owner,)),), caps=load_caps,
                ))
                reads += cold + amount
                mte2 += gathers * dma_bytes

            ops, ub_copies = _mrope_vector_work(
                rows, gathers, tiles, scratch_lanes, cache, inv, reg_pairs=reg_pairs, query=label == "q", head_dim=head_dim,
            )
            ub_work = tuple(term for term in (
                PipeWorkTerm("ub_read_bytes", ub_copies, "bytes"), PipeWorkTerm("ub_write_bytes", ub_copies, "bytes"),
            ) if term.pipe in rates)
            append(LeafStageSpec(
                f"rotate_{suffix}", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),), extended=ub_work),
                stream_id=op.stream_id, placement=(PipePlacement("aiv", (owner,)),), caps=(vec_cap,),
            ))
            append(LeafStageSpec(
                f"store_{suffix}", latency_ms=tiles * (_MTE3_STARTUP_CYCLES * cycle_ms + store_flag),
                stream_id=op.stream_id, hbm_accesses=(_mrope_access(die, output, output, sector, write=True,
                                            operand_port=EMPTY_SLOT if copy_outputs else outputs[label]),),
                allocations=(BufferAllocation(allocation.name, "ub", ub, (owner,), "release"),) if label == "k" else (),
                placement=(PipePlacement("mte3", (owner,)),), caps=store_caps,
            ))
            stores[label].append(f"store_{suffix}")
            reads += activation
            writes += output
            mte3 += output
            mte2 += activation
            flops += ops
            ub_copy_bytes += ub_copies

    temporary_bytes = writes if owners and copy_outputs else 0
    if temporary_bytes:
        # The ACLNN executor launches a ViewCopy for each temporary result
        # after RopeWithSinCosCache has completed both Q and K.
        prior = (*stores["q"], *stores["k"])
        l2_reuse = "l2" in rates and writes <= arch.l2_bytes * arch.l2_effective_fraction
        for label, heads in zip(("q", "k"), cache.heads, strict=True):
            amount = tokens * heads * inv.output_row_bytes
            access = _mrope_access(die, amount, amount, sector)
            if l2_reuse:
                access = replace(access, hit_bytes=amount, miss_bytes=0, dram_service_bytes=0)
                hits += amount
            else:
                reads += amount
            copy_in, copy_out = f"viewcopy_load_{label}", f"viewcopy_store_{label}"
            stages.extend((
                LeafStageSpec(copy_in, stream_id=op.stream_id, hbm_accesses=(access,)),
                LeafStageSpec(copy_out, stream_id=op.stream_id,
                              hbm_accesses=(_mrope_access(die, amount, amount, sector, write=True,
                                                          operand_port=outputs[label]),)),
            ))
            edges.extend(SyncEdge(source, copy_in) for source in prior)
            edges.append(SyncEdge(copy_in, copy_out))
            prior = (copy_out,)
            mte2 += amount
            mte3 += amount
            writes += amount

    work = ResourceWorkTerms(
        aiv_ops_by_dtype=(("fp32", flops),) if flops else (),
        mte2_aiv_bytes=mte2, mte3_bytes=mte3, hbm_read_bytes=reads, hbm_write_bytes=writes, l2_bytes=hits,
        extended=tuple(term for term in (
            PipeWorkTerm("ub_read_bytes", ub_copy_bytes, "bytes"), PipeWorkTerm("ub_write_bytes", ub_copy_bytes, "bytes"),
        ) if term.amount and term.pipe in rates),
    )
    memory = MemoryFootprintDelta(ub_peak_bytes=ub_peak, hbm_read_bytes=reads, hbm_write_bytes=writes,
                                  l2_hit_bytes=hits, l2_miss_bytes=reads + writes,
                                  workspace_peak_bytes=temporary_bytes)
    bound = _lower_bound(arch, work, memory, peak, None, launch_floor)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "AIV", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, overlap,
        emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
        floor=LowerBoundFloor(minimum_ms=max(launch_floor, bound.hbm_floor_us / MS_PER_SECOND),
                              provenance="hardware_invocation" if launch_floor else "none"),
        memory_delta=memory,
    )


def _qkv_rmsnorm_rope_cache_owners(
    tokens: int, h_q: int, h_k: int, h_v: int, aiv_total: int, *, membase: bool,
) -> tuple[int, int, int, int]:
    """Return (active_cores, q_cores, k_cores, v_cores) for QkvRmsNormRopeCache."""
    if tokens <= 0 or aiv_total <= 0:
        return 0, 0, 0, 0
    if not membase:
        # Arch35 regbase partitions strictly across tokens min(T, aiv).
        used = min(aiv_total, tokens)
        block_factor = -(-tokens // used)
        active = -(-tokens // block_factor)
        return active, active, active, active
    # Arch22 DS MPMD partitions across (Q, K, V) heads to saturate all AIV cores.
    total_heads = h_q + h_k + h_v
    token_sum_q = tokens * h_q
    token_sum_k = tokens * h_k
    token_sum_v = tokens * h_v
    core_num_kv = (
        (aiv_total * (h_k + h_v)) // total_heads
        if aiv_total * (h_k + h_v) >= total_heads
        else _QKV_CACHE_MIN_KV_CORES
    )
    core_num_kv = min(aiv_total, max(_QKV_CACHE_MIN_KV_CORES, core_num_kv)) if aiv_total >= _QKV_CACHE_MIN_KV_CORES else 1
    if core_num_kv <= _QKV_CACHE_MIN_KV_CORES:
        core_num_k = 1
        core_num_v = max(1, core_num_kv - core_num_k)
    else:
        raw_k = int(core_num_kv * _QKV_CACHE_MPMD_K_SHARE + _QKV_CACHE_MPMD_CEIL_BIAS)
        core_num_k = core_num_kv - 1 if raw_k >= core_num_kv else max(1, raw_k)
        core_num_v = core_num_kv - core_num_k
    block_factor_k = -(-token_sum_k // core_num_k)
    block_dim_k = -(-token_sum_k // block_factor_k)
    block_factor_v = -(-token_sum_v // core_num_v)
    block_dim_v = -(-token_sum_v // block_factor_v)
    core_num_q = max(1, aiv_total - block_dim_k - block_dim_v)
    block_factor_q = -(-token_sum_q // core_num_q)
    block_dim_q = -(-token_sum_q // block_factor_q)
    active = min(aiv_total, block_dim_q + block_dim_k + block_dim_v)
    return active, block_dim_q, block_dim_k, block_dim_v


def _resolve_qkv_cache_geometry(
    op: PhysicalKernelOp, spec: VectorNormKernelSpec,
) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Recover (tokens, h_q, h_k, h_v, head_dim, rope_dim, qkv_b, k_b, v_b, cos_b)."""
    qkv_in = _rotary_input(op, _QKV_NAMES)
    q_out = _rotary_output(op, _QUERY_OUTPUT_NAMES)
    k_cache = _rotary_output(op, _K_CACHE_NAMES) or _rotary_input(op, _K_CACHE_NAMES)
    v_cache = _rotary_output(op, _V_CACHE_NAMES) or _rotary_input(op, _V_CACHE_NAMES)
    cos_in = _rotary_input(op, _COS_NAMES)
    rotary = spec.rotary.value if spec.rotary.present else None

    head_dim = spec.head_dim or (rotary.head_dim if rotary is not None else 0)
    if head_dim <= 0:
        raise ValueError("qkv_rmsnorm_rope_cache_requires_head_dim")
    rope_dim = (rotary.rotary_width if rotary is not None else head_dim) or head_dim
    tokens = (
        qkv_in.logical_shape[0]
        if qkv_in is not None and len(qkv_in.logical_shape) >= 2
        else (q_out.logical_shape[0] if q_out is not None and len(q_out.logical_shape) >= 2 else spec.rows)
    )
    q_width = math.prod(q_out.logical_shape[1:]) if q_out is not None and len(q_out.logical_shape) >= 2 else 0
    h_q = (q_width // head_dim) if q_width else (rotary.num_heads if rotary is not None else spec.num_heads)
    qkv_width = math.prod(qkv_in.logical_shape[1:]) if qkv_in is not None and len(qkv_in.logical_shape) >= 2 else spec.width
    h_k = 0
    if k_cache is not None and len(k_cache.logical_shape) == _QKV_CACHE_PA_NZ_RANK:
        h_k = (k_cache.logical_shape[1] * k_cache.logical_shape[3]) // head_dim
    if h_k <= 0 and qkv_width > h_q * head_dim:
        h_k = (qkv_width // head_dim - h_q) // 2
    if h_k <= 0:
        h_k = h_q
    h_v = h_k
    if v_cache is not None and len(v_cache.logical_shape) == _QKV_CACHE_PA_NZ_RANK:
        h_v = (v_cache.logical_shape[1] * v_cache.logical_shape[3]) // head_dim
    if tokens < 0 or h_q < 1 or h_k < 1 or h_v < 1 or rope_dim < 2 or rope_dim % 2:
        raise ValueError("qkv_rmsnorm_rope_cache_invalid_geometry")
    qkv_bytes = math.ceil(dtype_bytes(qkv_in.dtype if qkv_in is not None else spec.input_dtype))
    k_bytes = math.ceil(dtype_bytes(k_cache.dtype if k_cache is not None else spec.output_dtype))
    v_bytes = math.ceil(dtype_bytes(v_cache.dtype if v_cache is not None else spec.output_dtype))
    cos_default = rotary.coefficient_dtype if rotary is not None else spec.input_dtype
    cos_bytes = math.ceil(dtype_bytes(cos_in.dtype if cos_in is not None else cos_default))
    return tokens, h_q, h_k, h_v, head_dim, rope_dim, qkv_bytes, k_bytes, v_bytes, cos_bytes


def _build_qkv_rmsnorm_rope_cache_program(
    op: PhysicalKernelOp, spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv,
    arch: DieMicroarchSpec, overlap: StreamOverlapContract, capture: CaptureEligibility,
) -> LeafExecutionProgram:
    """White-box physics for QkvRmsNormRopeCache (A3 MPMD vs A5 token-only + PA_NZ 32B scatter)."""
    abi = op.abi_binding
    tokens, h_q, h_k, h_v, head_dim, rope_dim, qkv_b, k_b, v_b, cos_b = _resolve_qkv_cache_geometry(op, spec)
    cores = overlap.aiv_core_partition or tuple(range(arch.aiv_count))
    membase = _is_membase_soc(hw)
    active, q_cores, k_cores, v_cores = _qkv_rmsnorm_rope_cache_owners(
        tokens, h_q, h_k, h_v, len(cores), membase=membase,
    )
    active_units = cores[:active]
    q_units = cores[:min(q_cores, len(cores))] if membase else active_units
    kv_units = (cores[len(q_units):min(len(cores), len(q_units) + k_cores + v_cores)] or active_units) if membase else active_units
    die = op.occurrence_key[2]
    sector = arch.l2_sector_bytes
    scatter_sector = max(_PA_NZ_SCATTER_BYTES, sector)
    is_k_quant = k_b == _QKV_CACHE_INT8_BYTES
    is_v_quant = v_b == _QKV_CACHE_INT8_BYTES
    qkv_read = tokens * (h_q + h_k + h_v) * head_dim * qkv_b
    gamma_read = _QKV_CACHE_GAMMA_COUNT * head_dim * qkv_b
    cos_sin_read = COS_SIN_TENSOR_COUNT * tokens * rope_dim * cos_b
    index_read = tokens * _INT64_POSITION_BYTES
    quant_param_read = (
        _QKV_CACHE_QUANT_PARAM_PLANES
        * ((h_k if is_k_quant else 0) + (h_v if is_v_quant else 0))
        * head_dim * int(_FP32_BYTES)
    )
    q_write = tokens * h_q * head_dim * qkv_b
    k_cache_logical = tokens * h_k * head_dim * k_b
    v_cache_logical = tokens * h_v * head_dim * v_b
    k_chunks = -(-k_cache_logical // _PA_NZ_SCATTER_BYTES) if k_cache_logical else 0
    v_chunks = -(-v_cache_logical // _PA_NZ_SCATTER_BYTES) if v_cache_logical else 0
    k_scatter_dram = k_chunks * scatter_sector
    v_scatter_dram = v_chunks * scatter_sector

    load_caps, store_caps = _stage_caps(hw)
    scatter_bw = hw.gather_cold_bw(_PA_NZ_SCATTER_BYTES, scatter=True)
    mte3_per_aiv = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0.0)
    kv_store_caps: tuple[PipeCapTerm, ...] = (
        (PipeCapTerm("mte3", mte3_per_aiv * len(kv_units) / MS_PER_SECOND, rate_scope="chip_total"),)
        if mte3_per_aiv and kv_units else ()
    )
    if scatter_bw.found and kv_units:
        kv_store_caps += (
            PipeCapTerm("hbm_w", scatter_bw.value * len(kv_units) / (arch.aiv_count * MS_PER_SECOND), rate_scope="chip_total"),
        )
    elif store_caps:
        kv_store_caps += tuple(cap for cap in store_caps if cap.pipe == "hbm_w")

    qkv_port = _rotary_port(op.input_ports, _QKV_NAMES)
    gamma_q_port = _rotary_port(op.input_ports, _GAMMA_Q_NAMES)
    gamma_k_port = _rotary_port(op.input_ports, _GAMMA_K_NAMES)
    cos_port = _rotary_port(op.input_ports, _COS_NAMES)
    sin_port = _rotary_port(op.input_ports, _SIN_NAMES)
    index_port = _rotary_port(op.input_ports, _POSITION_NAMES)
    q_out_port = _rotary_port(op.output_ports, _QUERY_OUTPUT_NAMES)
    k_cache_port = _rotary_port(op.output_ports, _K_CACHE_NAMES)
    if not k_cache_port.present:
        k_cache_port = _rotary_port(op.input_ports, _K_CACHE_NAMES)
    v_cache_port = _rotary_port(op.output_ports, _V_CACHE_NAMES)
    if not v_cache_port.present:
        v_cache_port = _rotary_port(op.input_ports, _V_CACHE_NAMES)

    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    reads = writes = mte2 = mte3 = flops = ub_peak = 0
    precision: ComputePrecision = "fp32"
    vector_peak = dict(hw.vector_peaks_tflops)[precision] if tokens else 0.0
    if tokens and active_units:
        read_accesses = [
            _mrope_access(die, qkv_read, _round_up(qkv_read, _UB_ALIGNMENT_BYTES), sector, operand_port=qkv_port),
            _mrope_access(die, gamma_read // 2, _round_up(gamma_read // 2, _UB_ALIGNMENT_BYTES), sector, operand_port=gamma_q_port),
            _mrope_access(die, gamma_read // 2, _round_up(gamma_read // 2, _UB_ALIGNMENT_BYTES), sector, operand_port=gamma_k_port),
            _mrope_access(die, cos_sin_read // 2, _round_up(cos_sin_read // 2, _UB_ALIGNMENT_BYTES), sector, operand_port=cos_port),
            _mrope_access(die, cos_sin_read // 2, _round_up(cos_sin_read // 2, _UB_ALIGNMENT_BYTES), sector, operand_port=sin_port),
            _mrope_access(die, index_read, _round_up(index_read, _UB_ALIGNMENT_BYTES), sector, operand_port=index_port),
        ]
        if quant_param_read:
            k_scale_port = _rotary_port(op.input_ports, _K_SCALE_NAMES)
            read_accesses.append(_mrope_access(
                die, quant_param_read, _round_up(quant_param_read, _UB_ALIGNMENT_BYTES), sector, operand_port=k_scale_port,
            ))
        reads = int(sum(access.dram_service_bytes for access in read_accesses))
        mte2 = sum(access.aligned_bytes for access in read_accesses)

        qk_heads = tokens * (h_q + h_k)
        norm_ops = qk_heads * (head_dim * (_QKV_RMSNORM_ALU_OPS_PER_ELEM + 2) + 1)
        rope_ops = qk_heads * rope_dim * _QKV_ROPE_ALU_OPS_PER_ELEM
        quant_elems = tokens * ((h_k if is_k_quant else 0) + (h_v if is_v_quant else 0)) * head_dim
        quant_ops = quant_elems * _QKV_QUANT_ALU_OPS_PER_ELEM
        casts = qk_heads * head_dim * 2 if qkv_b < int(_FP32_BYTES) else 0
        flops = norm_ops + rope_ops + quant_ops + casts

        q_out_access = _mrope_access(die, q_write, _round_up(q_write, _UB_ALIGNMENT_BYTES), sector, write=True, operand_port=q_out_port)
        k_scatter_access = DirectionalHbmAccess(
            die, "write", k_cache_logical, k_chunks * _PA_NZ_SCATTER_BYTES,
            0, k_scatter_dram, scatter_sector, k_scatter_dram, "mte3", operand_port=k_cache_port,
        )
        v_scatter_access = DirectionalHbmAccess(
            die, "write", v_cache_logical, v_chunks * _PA_NZ_SCATTER_BYTES,
            0, v_scatter_dram, scatter_sector, v_scatter_dram, "mte3", operand_port=v_cache_port,
        )
        writes = int(
            q_out_access.dram_service_bytes
            + k_scatter_access.dram_service_bytes
            + v_scatter_access.dram_service_bytes
        )
        mte3 = q_out_access.aligned_bytes + k_scatter_access.aligned_bytes + v_scatter_access.aligned_bytes
        per_token_ub = (
            (h_q + h_k + h_v) * head_dim * qkv_b
            + COS_SIN_TENSOR_COUNT * rope_dim * cos_b
            + h_k * head_dim * k_b + h_v * head_dim * v_b
        )
        ub_peak = min(arch.ub_bytes, gamma_read + quant_param_read + per_token_ub + _QKV_CACHE_UB_RESERVED_BYTES)

        nominal = vector_peak * _OPS_PER_TFLOP / arch.aiv_count
        measured = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0)
        vec_cap = PipeCapTerm("aiv", min(nominal, measured or nominal) / MS_PER_SECOND, rate_scope="per_aiv")
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
        load_flag = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag_ns) / _NS_PER_MS
        store_flag = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag_ns) / _NS_PER_MS
        alloc = BufferAllocation("qkv_cache_ub", "ub", ub_peak, active_units, lifetime="invocation")
        stages = [
            LeafStageSpec(
                "load_qkv_inputs", allocations=(alloc,), stream_id=op.stream_id,
                hbm_accesses=tuple(read_accesses), placement=(PipePlacement("mte2_aiv", active_units),),
                caps=load_caps, latency_ms=load_flag,
            ),
            LeafStageSpec(
                "rmsnorm_rope_compute", ResourceWorkTerms(aiv_ops_by_dtype=((precision, flops),)),
                stream_id=op.stream_id, placement=(PipePlacement("aiv", active_units),),
                caps=(vec_cap,),
            ),
            LeafStageSpec(
                "store_q_out", stream_id=op.stream_id,
                hbm_accesses=(q_out_access,), placement=(PipePlacement("mte3", q_units),),
                caps=store_caps, latency_ms=store_flag,
            ),
            LeafStageSpec(
                "scatter_pa_nz_kv_cache", stream_id=op.stream_id,
                allocations=(BufferAllocation(alloc.name, "ub", ub_peak, active_units, "release"),),
                hbm_accesses=(k_scatter_access, v_scatter_access),
                placement=(PipePlacement("mte3", kv_units),),
                caps=kv_store_caps, latency_ms=store_flag,
            ),
        ]
        edges = [
            SyncEdge("load_qkv_inputs", "rmsnorm_rope_compute"),
            SyncEdge("rmsnorm_rope_compute", "store_q_out"),
        ]
        if membase:
            edges.append(SyncEdge("rmsnorm_rope_compute", "scatter_pa_nz_kv_cache"))
        else:
            edges.append(SyncEdge("store_q_out", "scatter_pa_nz_kv_cache"))

    launch_floor = next((ms for role, ms in arch.invocation_floors_ms if role == "vector"), 0.0) if tokens else 0.0
    work = ResourceWorkTerms(
        aiv_ops_by_dtype=((precision, flops),) if flops else (),
        mte2_aiv_bytes=mte2, mte3_bytes=mte3, hbm_read_bytes=reads, hbm_write_bytes=writes,
    )
    memory = MemoryFootprintDelta(
        ub_peak_bytes=ub_peak, l2_miss_bytes=reads + writes, hbm_read_bytes=reads, hbm_write_bytes=writes,
    )
    bound = _lower_bound(arch, work, memory, vector_peak, None, launch_floor)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "AIV", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, overlap,
        emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
        floor=LowerBoundFloor(minimum_ms=max(launch_floor, bound.hbm_floor_us / MS_PER_SECOND),
                              provenance="hardware_invocation" if launch_floor else "none"),
        memory_delta=memory,
    )


def _partial_tiles(
    capacity: int, width: int, block: int, head_block: int, tokens: int, heads: int,
    *, membase: bool, single_shared: bool,
) -> tuple[int, int, int]:
    """Return passes, peak UB and GM coefficient rows for a mixed RoPE owner."""
    row = _round_up(width * int(_FP32_BYTES), _UB_ALIGNMENT_BYTES)
    if membase:
        # InplacePartialRotaryMul membase tiling: a gather index plane is fixed
        # and both X and Y double buffers hold FP32 rows. When all heads exceed
        # UB, slice heads inside the same token-parallel core (TilingSplitNMixed).
        indices = heads * row
        per_token = _PARTIAL_DOUBLE_BUFFERED_PAIR * (indices + row)
        if capacity > indices and (capacity - indices) >= per_token:
            tile = min(block, (capacity - indices) // per_token)
            return -(-tokens // tile), indices + tile * per_token, tokens
        coeff = _PARTIAL_DOUBLE_BUFFERED_PAIR * row
        per_head = (_PARTIAL_DOUBLE_BUFFERED_PAIR + 1) * row
        head_tile = max(1, min(heads, (capacity - coeff) // per_head))
        head_slices = -(-heads // head_tile)
        return tokens * head_slices, min(capacity, head_tile * per_head + coeff), tokens
    # DAV_3510 AB tiles use two double-buffered BF16 queues plus two
    # FP32 coefficient queues. In the single broadcast case cos and sin
    # stay in single buffers across all head tiles.
    data = _PARTIAL_DOUBLE_BUFFERED_PAIR * _round_up(width * 2, _UB_ALIGNMENT_BYTES)
    coeff = (2 if single_shared else _PARTIAL_DOUBLE_BUFFERED_PAIR) * row
    head_tile = min(head_block, (capacity - coeff) // data)
    if head_tile < 1:
        raise ValueError("rotary_row_exceeds_ub")
    per_token = head_tile * data + coeff
    token_tile = min(block, capacity // per_token)
    head_slices = -(-heads // head_tile)
    copies = tokens if single_shared else tokens * head_slices
    return head_slices * -(-tokens // token_tile), per_token * token_tile, copies


def _vector_work(
    hw: ResolvedHardwareEnv, invocation: _RotaryInvocation, precision: ComputePrecision,
    rows: int, tokens: int, vector_peak: float, simt_rate: float,
) -> tuple[int, tuple[PipeCapTerm, ...]]:
    width = invocation.width
    passes, sign_rows, sign_width = rotary_invocation_lanes(
        tokens, rows, width, invocation.casts_per_element, interleaved=invocation.interleaved,
        dual=invocation.dual, indexed=invocation.indexed, precompute=invocation.precompute,
    )
    useful = rotary_lane_work(passes, rows, width, sign_rows, sign_width)
    if invocation.partial_inplace:
        useful = partial_rotary_work(tokens, rows // tokens, width) if tokens else 0
    if simt_rate:
        warp_instructions = rows * (_round_up(width, _SIMT_WARP_LANES) // _SIMT_WARP_LANES * passes + 1)
        equivalent_ops = useful * dict(hw.vector_peaks_tflops)["vector"] / vector_peak
        # Use the SIMT service ceiling for the compute stage's equivalent work.
        return useful, (PipeCapTerm("aiv", equivalent_ops * simt_rate / (warp_instructions * MS_PER_SECOND)),)
    lanes = int(VECTOR_WIDTH_BYTES / dtype_bytes(precision))
    issued = passes * rows * _round_up(width, lanes)
    issued += sign_rows * _round_up(sign_width, lanes)
    if invocation.interleaved:
        issued += rows * _round_up(width, lanes)  # UB permutation of the paired lanes.
    if invocation.partial_inplace:
        issued = max(issued, useful)
    measured = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0)
    nominal = vector_peak * _OPS_PER_TFLOP / hw.microarch.value.aiv_count
    measured_prec = measured * (_FP32_BYTES / dtype_bytes(precision)) if measured else 0.0
    per_aiv = min(nominal, measured_prec) if measured_prec else nominal
    cap = PipeCapTerm("aiv", per_aiv * useful / issued / MS_PER_SECOND, rate_scope="per_aiv")
    return useful, (cap,)


def _stage_caps(hw: ResolvedHardwareEnv) -> tuple[tuple[PipeCapTerm, ...], tuple[PipeCapTerm, ...]]:
    store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0.0)
    read = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(0.0)
    write = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(0.0)
    # Each compute and store stage is placed on exactly one AIV. The
    # per-AIV cap is also that stage's aggregate service ceiling.
    return (
        (PipeCapTerm("hbm_r", read / 1000, rate_scope="chip_total"),) if read else (),
        tuple(cap for cap in (
            PipeCapTerm("mte3", store / 1000, rate_scope="per_aiv") if store else None,
            PipeCapTerm("hbm_w", write / 1000, rate_scope="chip_total") if write else None,
        ) if cap is not None),
    )


def _hbm_time_us(arch: DieMicroarchSpec, memory: MemoryFootprintDelta) -> float:
    if not (memory.hbm_read_bytes or memory.hbm_write_bytes):
        return 0.0
    read_us = memory.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
    write_us = memory.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
    return max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)


def _lower_bound(
    arch: DieMicroarchSpec, work: ResourceWorkTerms, memory: MemoryFootprintDelta,
    vector_peak: float, l2_rate: float | None, dispatch: float,
) -> TheoreticalLowerBound:
    flops = work.total_aiv_ops
    compute_us = flops / (vector_peak * 1e6) if flops else 0.0
    hbm_us = _hbm_time_us(arch, memory)
    launch_us = dispatch * 1000
    l2_us = memory.l2_hit_bytes * 1e6 / l2_rate if l2_rate is not None else 0.0
    return TheoreticalLowerBound(
        max(compute_us, l2_us), hbm_us, 0.0, launch_us,
        l_star_us=max(compute_us, l2_us, hbm_us, launch_us),
    )
