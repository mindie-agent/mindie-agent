# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""GDN standalone, GDN decode-wave, and generic recurrent decode-wave helpers.

[Role] Provide typed GDN and recurrent decode-wave stage builders for ``recurrent.leaf``.
[Invariants] Preserve active owner waves, intra-core vStep tiling, and resource conservation.
[Timeouts & Locks] Pure in-memory calculations; no locks or I/O.
[Side-Effect Policy] Zero import side effects; returns immutable stage specs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    ExtendedPipeName,
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    GDN_DECODE_VECTOR_LANE_ALIGNMENT,
    GdnParams,
    RecurrentKernelSpec,
    gdn_decode_token_vector_ops,
    gdn_gate_work,
)
from mindie_agent.sim.ir.op_enums import (
    AlignmentRule,
    DeviceArch,
    DTypeAlias,
    LeafVariant,
    NativeImplementation,
    OperandName,
    PrimitiveMode,
    StepRole,
)
from mindie_agent.sim.ir.physical_plan import KernelVariant, PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes

_FP32_RECORD_BYTES: Final = 4
_BF16_BYTES: Final = 2
_FLOPS_PER_MAC: Final = 2
_QK_INPUT_COUNT: Final = 2
_GDN_HUPDATE_K_SLICE: Final = 64
_GDN_HUPDATE_K_SLICES: Final = 2
_GDN_OUTPUT_BK: Final = 128
_GDN_OUTPUT_BV: Final = 128
_GDN_QH_QK_OPERANDS: Final = 3  # Q is issued for both products, K only for QK.
_GDN_CAUSAL_DECAY_OPS: Final = 8  # Difference, safe exp (compare/select/exp), scale, causal compare/select, cast.
_GDN_OUTPUT_FUSE_OPS: Final = 5  # Decay, two scales, add and export cast.
_GDN_PREFIX_STATE_READS: Final = 6
_GDN_PREFIX_STATE_WRITES: Final = 4
_MX_GROUP_ELEMENTS: Final = 32
_GDN_MAX_MTP_ROWS: Final = 8
_GDN_VSTEP_ALIGNMENT: Final = 8
_GDN_ARCH22_UB_RESERVE_BYTES: Final = 128
_GDN_ARCH22_QK_BYTES_PER_ROW: Final = 12
_GDN_ARCH22_V_BYTES_PER_ROW: Final = 6
_GDN_ARCH22_GATE_BETA_BYTES_PER_ROW: Final = 10
_GDN_ARCH22_V_SCRATCH_BYTES: Final = 12
_GDN_ARCH35_STATE_TILE_ELEMENTS: Final = 8192
_GDN_ARCH35_VSTEP_LIMIT: Final = 256
_GDN_ARCH35_STATE_QUEUE_COUNT: Final = 3
_GDN_ARCH35_SCRATCH_UB_BYTES: Final = (2 * 32 + 5 * 16 + 2) * 1024
_GDN_ARCH22_COMPUTE_BARRIERS: Final = 11
_GDN_ARCH35_COMPUTE_BARRIERS: Final = 8
_GDN_NORM_OPS_PER_LANE: Final = 5
_GDN_INDEX_BYTES: Final = 4
# vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py, launch and register loop.
_RECOVER_V_TILE: Final = 64
_RECOVER_A5_V_TILE: Final = 128
_RECOVER_A5_MIN_HEAD_PROGRAMS: Final = 96
_COMMIT_HEAD_TILE: Final = 2
_COMMIT_UB_MATRICES: Final = 2
_COMMIT_BOUNDARY_MATRICES: Final = 6
_COMMIT_HEADROOM_ROWS: Final = 2
_COMMIT_TABLE_FIELDS: Final = 4  # Base and stride for the checkpoint and replay.
_COMMIT_TABLE_ITEM_BYTES: Final = 8
_RECOVER_STATE_OPS: Final = 7  # decay, two products/reductions and the outer product update
_RECOVER_NORM_OPS: Final = 3  # square, sum and normalize
_MS_PER_S: Final = 1000
_NS_PER_MS: Final = 1_000_000
_NS_PER_S: Final = 1_000_000_000

GDN_STANDALONE_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset({
    "gdn_recurrent_output",
    "pcp_gdn_hupdate",
    "pcp_gdn_prefix_scan",
})
_GDN_CUBE_PRECISION: Final[Mapping[str, ComputePrecision]] = MappingProxyType({
    "fp16": "fp16",
    "float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
})


def supply_bytes(elements: int, dtype: str) -> int:
    """Packed MX storage includes the scale byte of each whole 32-element block."""
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1", "mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / _MX_GROUP_ELEMENTS) * round(_MX_GROUP_ELEMENTS * dtype_bytes(dtype))
    if dtype == "w8a8":
        dtype = "int8"
    return ceil(elements * dtype_bytes(dtype))


def copy_work(read: float, write: float) -> ResourceWorkTerms:
    """Build MTE2/MTE3 + HBM resource work for a pure vector-side DMA transfer."""
    return ResourceWorkTerms(
        mte2_aiv_bytes=read,
        mte3_bytes=write,
        hbm_read_bytes=read,
        hbm_write_bytes=write,
    )


def copy_stage(name: str, work: ResourceWorkTerms, pipe: PipeName, owners: tuple[int, ...]) -> LeafStageSpec:
    """Build a single-pipe placed copy stage."""
    return LeafStageSpec(name, work, placement=(PipePlacement(pipe, owners),))


def active_rows(spec: RecurrentKernelSpec, initial: bool) -> tuple[tuple[int, bool], ...]:
    """Filter live positive-length sequence rows and pair each with its warm-state flag."""
    slots = tuple((i.value if i.present else None) for i in spec.cache_indices) or (None,) * len(spec.lengths)
    initialized = spec.has_initial_state or (initial,) * len(spec.lengths)
    return tuple(
        (n, w)
        for n, s, w in zip(spec.lengths, slots, initialized, strict=True)
        if n > 0 and (s is None or s >= 0)
    )


def gdn_decode_operands(spec: RecurrentKernelSpec, ports: tuple[TensorPortContract, ...]) -> RecurrentKernelSpec:
    """A fused call binds raw g and beta. Unfused CANN consumes a processed FP32 decay."""
    if not spec.gdn.present or spec.variant not in {KernelVariant.GDN_DECODE.value, LeafVariant.RECOVER_SSM_VERIFY.value, KernelVariant.RECOVER_SSM_COMMIT.value}:
        return spec
    # RecoverSSM consumes raw projections (activation precision), not the
    # processed FP32 decay of the unfused native call.
    params, state = spec.gdn.value, spec.state_dtype
    verify = spec.variant == LeafVariant.RECOVER_SSM_VERIFY.value
    if verify:
        params = replace(params, gate_dtype=spec.dtype, beta_dtype=spec.dtype)
    seen: set[str] = set()
    for port in ports:
        name = port.port_name.removesuffix("_ptr")
        if name == PhysicalPort.GATE.value or (verify and name == OperandName.A.value):
            name = "g"
        if verify and name == OperandName.B.value:
            name = "beta"
        if name in {OperandName.CHECKPOINT_STATE.value, OperandName.STATE_REF.value}:
            name = "state"
        if name not in {OperandName.G.value, OperandName.BETA.value, PhysicalPort.STATE.value}:
            continue
        if name in seen:
            raise ValueError(f"gdn_decode_duplicate_operand:{name}")
        seen.add(name)
        if name == OperandName.G.value:
            params = replace(params, gate_dtype=port.dtype)
        elif name == OperandName.BETA.value:
            params = replace(params, beta_dtype=port.dtype)
        else:
            state = port.dtype
    return replace(spec, gdn=Slot.of(params), state_dtype=state)


def gdn_output_work(spec: RecurrentKernelSpec) -> ResourceWorkTerms:
    """chunk_o.py issues full BT x BK x BV dots, while masking GM rows and channels."""
    g = spec.gdn.value
    if spec.dtype not in _GDN_CUBE_PRECISION:
        raise ValueError(f"unsupported_gdn_standalone_dtype:{spec.dtype}")
    rows = sum(spec.lengths)
    bt = g.chunk_size
    chunks = sum(ceil(q / bt) for q in spec.lengths)
    key_tiles, value_tiles = ceil(g.dk / _GDN_OUTPUT_BK), ceil(g.dv / _GDN_OUTPUT_BV)
    k, v = key_tiles * _GDN_OUTPUT_BK, value_tiles * _GDN_OUTPUT_BV
    issued_rows = chunks * g.hv * bt
    pairs = issued_rows * bt * value_tiles
    flops = _FLOPS_PER_MAC * (issued_rows * k * v + pairs * (k + _GDN_OUTPUT_BV))
    # The program grid is (cdiv(V, BV), N*H). Each V tile recomputes QK
    # and reloads g. The h buffer uses k.dtype, independently of h0 and ht.
    item = supply_bytes(1, spec.dtype)
    read = (chunks * g.dk * g.dv + rows * (_QK_INPUT_COUNT * g.dk * value_tiles + g.dv)) * g.hv * item
    gate = rows * g.hv * value_tiles * supply_bytes(1, g.gate_dtype)
    write = rows * g.hv * g.dv * item
    # Q participates in two distinct products. K and Q feed QK, H feeds QH.
    mte1 = (issued_rows * (_GDN_QH_QK_OPERANDS * k * value_tiles + v) + chunks * g.hv * k * v + pairs) * item
    fixpipe = (_QK_INPUT_COUNT * issued_rows * v + pairs) * _FP32_RECORD_BYTES
    vector = pairs * _GDN_CAUSAL_DECAY_OPS + issued_rows * (v * _GDN_OUTPUT_FUSE_OPS + value_tiles)
    return ResourceWorkTerms(
        aic_flops=((_GDN_CUBE_PRECISION[spec.dtype], float(flops)),) if flops else (),
        aiv_ops_by_dtype=(("fp32", float(vector)),) if vector else (),
        mte1_bytes=mte1, fixpipe_bytes=fixpipe, mte2_aic_bytes=read, mte2_aiv_bytes=gate, mte3_bytes=write,
        hbm_read_bytes=read + gate, hbm_write_bytes=write,
    )


def gdn_standalone_work(op: PhysicalKernelOp, spec: RecurrentKernelSpec, implementation: str) -> ResourceWorkTerms:
    """Derive standalone GDN/PCP recurrence work strictly from typed RecurrentKernelSpec and ports."""
    if not spec.gdn.present:
        raise ValueError("gdn_kernel_requires_gdn_params")
    g, lengths = spec.gdn.value, spec.lengths
    rows, chunk = sum(lengths), g.chunk_size
    chunks = sum(ceil(q / chunk) for q in lengths)
    if implementation == "pcp_gdn_hupdate":
        phi_bytes = len(lengths) * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        kt, ks = _GDN_HUPDATE_K_SLICE, _GDN_HUPDATE_K_SLICES
        pairs = chunks * g.hv * (ks * kt) ** 2
        act_flops, fp32_flops = _FLOPS_PER_MAC * pairs * chunk, _FLOPS_PER_MAC * pairs * ks * kt
        vec_ops = chunks * g.hv * (chunk * (_QK_INPUT_COUNT + ks * kt) + (_QK_INPUT_COUNT * ks * ks + ks) * kt * kt)
        read = g.hv * (
            chunks * g.dk * g.dk * _FP32_RECORD_BYTES
            + rows * (_QK_INPUT_COUNT * g.dk * _BF16_BYTES + _FP32_RECORD_BYTES)
        )
        write = phi_bytes + chunks * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        aic: tuple[tuple[ComputePrecision, float], ...] = (
            (("bf16", float(act_flops)), ("fp32", float(fp32_flops))) if chunks else ()
        )
    elif implementation == "pcp_gdn_prefix_scan":
        out_s = (
            op.output_ports[0].logical_shape if op.output_ports and op.output_ports[0].logical_shape
            else op.outputs[0].logical_shape if op.outputs and op.outputs[0].logical_shape else ()
        )
        in_s = (
            op.input_ports[0].logical_shape if op.input_ports and op.input_ports[0].logical_shape
            else op.inputs[0].logical_shape if op.inputs and op.inputs[0].logical_shape else ()
        )
        if not (out_s or in_s):
            raise ValueError("pcp_gdn_prefix_scan_requires_peer_port_shape")
        peers = out_s[0] if out_s else max(0, in_s[0] - 1)
        phi_bytes = len(lengths) * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        state_bytes = len(lengths) * g.hv * g.dk * g.dv * _FP32_RECORD_BYTES
        work = peers * len(lengths) * g.hv * g.dk * g.dv
        aic = (("fp32", float(_FLOPS_PER_MAC * work * g.dk)),) if work else ()
        vec_ops = _QK_INPUT_COUNT * work
        read = (1 + peers * _GDN_PREFIX_STATE_READS) * state_bytes + peers * phi_bytes
        write = (1 + peers * _GDN_PREFIX_STATE_WRITES) * state_bytes
    elif implementation == NativeImplementation.GDN_RECURRENT_OUTPUT.value:
        return gdn_output_work(spec)
    else:
        raise ValueError(f"unsupported_standalone_gdn:{implementation}")
    return ResourceWorkTerms(
        aic_flops=aic,
        aiv_ops_by_dtype=(("fp32", float(vec_ops)),) if vec_ops else (),
        mte2_aiv_bytes=float(read),
        mte3_bytes=float(write),
        hbm_read_bytes=float(read),
        hbm_write_bytes=float(write),
    )


def gdn_decode_tile(spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv) -> tuple[int, int]:
    """Compute intra-core serial vStep and UB footprint matching CANN RecurrentGatedDeltaRule."""
    g = spec.gdn.value
    dk, dv, heads = g.dk, g.dv, g.hv
    if min(dk, dv, heads) <= 0 or spec.state_dtype not in {DTypeCode.FP32, DTypeAlias.FLOAT32.value, DTypeCode.BF16, DTypeAlias.BFLOAT16.value}:
        raise ValueError("gdn_decode_invalid_state_geometry")
    state_item = supply_bytes(1, spec.state_dtype)
    arch = hw.microarch.value
    a_dk = align_up(dk, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    a_dv = align_up(dv, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    if hw.soc_arch == "A5":
        v_step = _GDN_ARCH35_STATE_TILE_ELEMENTS // a_dk
        if v_step > _GDN_ARCH35_VSTEP_LIMIT:
            v_step = _GDN_ARCH35_VSTEP_LIMIT - 1
        v_step = (v_step // GDN_DECODE_VECTOR_LANE_ALIGNMENT) * GDN_DECODE_VECTOR_LANE_ALIGNMENT
        if v_step < GDN_DECODE_VECTOR_LANE_ALIGNMENT:
            raise ValueError("gdn_decode_ub_capacity")
        ub_peak = (
            _GDN_ARCH35_STATE_QUEUE_COUNT * _GDN_ARCH35_STATE_TILE_ELEMENTS * state_item
            + _GDN_ARCH35_SCRATCH_UB_BYTES
        )
        if ub_peak > arch.ub_bytes:
            raise ValueError("gdn_decode_ub_capacity")
        return min(v_step, a_dv), ub_peak
    a_nv = align_up(heads, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    fixed = _GDN_ARCH22_UB_RESERVE_BYTES + _GDN_MAX_MTP_ROWS * (
        _GDN_ARCH22_QK_BYTES_PER_ROW * a_dk
        + _GDN_ARCH22_V_BYTES_PER_ROW * a_dv
        + _GDN_ARCH22_GATE_BETA_BYTES_PER_ROW * a_nv
    )
    coeff = (2 * state_item + 2 * _FP32_RECORD_BYTES) * a_dk + _GDN_ARCH22_V_SCRATCH_BYTES
    max_step = (arch.ub_bytes - fixed) // coeff // _GDN_VSTEP_ALIGNMENT * _GDN_VSTEP_ALIGNMENT
    if max_step < _GDN_VSTEP_ALIGNMENT:
        raise ValueError("gdn_decode_ub_capacity")
    passes = ceil(dv / max_step)
    v_step = align_up(ceil(dv / passes), _GDN_VSTEP_ALIGNMENT)
    return min(v_step, a_dv), arch.ub_bytes - _GDN_ARCH22_UB_RESERVE_BYTES


def gdn_head_queues(
    lengths: tuple[int, ...], heads: int, units: int, *, arch35: bool,
) -> tuple[tuple[int, ...], ...]:
    """IsCurrentBlock assigns consecutive whole heads, charging their full time depth."""
    if not lengths or min(*lengths, heads, units) <= 0:
        raise ValueError("gdn_invalid_head_grid")
    blocks = min(units, len(lengths) * heads)
    target = ceil(sum(lengths) * heads / blocks)
    # Only Arch35 ComputeAvgload raises the threshold to the longest request.
    if arch35:
        target = max(target, max(lengths))
    queues: list[tuple[int, ...]] = []
    current: list[int] = []
    load = 0
    for seq, length in enumerate(lengths):
        remaining = heads
        while remaining:
            count = min(remaining, ceil((target - load) / length))
            current.extend([seq] * count)
            remaining -= count
            load += count * length
            if load >= target:
                queues.append(tuple(current))
                current = []
                load = 0
    if current:
        queues.append(tuple(current))
    return tuple(queues)


def gdn_index_load(
    spec: RecurrentKernelSpec, ports: tuple[TensorPortContract, ...], units: tuple[int, ...], *, fla: bool,
) -> LeafStageSpec:
    """Read the packed slot table once, irrespective of the size of the state allocation."""
    fields = {"actual_seq_lengths", "ssm_state_indices", "num_accepted_tokens", "A_log", "dt_bias"}
    batch = len(spec.gdn_launch_lengths if fla else spec.lengths)
    size = sum(p.payload_bytes for p in ports if p.port_name in fields and not p.onchip_ub_resident)
    # When lowering an unprojected native call, the ABI still requires B lengths
    # (B+1 cumulative offsets in V2) and one INT32 state index per token.
    if not any(p.port_name == OperandName.ACTUAL_SEQ_LENGTHS.value for p in ports):
        size += (batch + int(fla)) * _GDN_INDEX_BYTES
    if not any(p.port_name == OperandName.SSM_STATE_INDICES.value for p in ports):
        size += sum(spec.lengths) * _GDN_INDEX_BYTES
    if (spec.speculative.present and spec.speculative.value.step_role == StepRole.TARGET_VERIFY.value
            and not any(p.port_name == OperandName.NUM_ACCEPTED_TOKENS.value for p in ports)):
        size += batch * _GDN_INDEX_BYTES
    blocks = min(len(units), batch * spec.gdn.value.hv)
    if fla:
        blocks = ceil(batch * spec.gdn.value.hv / ceil(batch * spec.gdn.value.hv / blocks))
    return copy_stage("load_state_indices", copy_work(size, 0), "mte2_aiv", units[:blocks])


@dataclass(frozen=True, slots=True)
class GdnVectorRates:
    """Per-AIV P07/P08/P09 rates for a chain of dependent FP32 instructions."""

    alu: float
    sfu: float
    reduce: float
    cast: float

    @classmethod
    def bind(cls, hw: ResolvedHardwareEnv) -> GdnVectorRates:
        rates = cls(
            hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0),
            hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0),
            hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv").value_or(0.0),
            hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv").value_or(0.0) / _FP32_RECORD_BYTES,
        )
        if hw.primitive_binding.mode != PrimitiveMode.DISABLED.value and min(rates.alu, rates.sfu, rates.reduce, rates.cast) <= 0:
            raise ModelingError("gdn_requires_p07_p08_p09_vector_rates")
        return rates

    def caps(
        self, owners: float, ops: float, reductions: int = 0, special: int = 0, casts: int = 0,
    ) -> tuple[PipeCapTerm, ...]:
        amounts = ((ops - reductions - special - casts, self.alu), (reductions, self.reduce),
                   (special, self.sfu), (casts, self.cast))
        if any(count < 0 for count, _ in amounts):
            raise ValueError("gdn_vector_work_split")
        if not ops or any(count and not rate for count, rate in amounts):
            return ()  # No calibrated cap when primitive binding is disabled.
        seconds = sum(count / rate for count, rate in amounts if count)
        return (PipeCapTerm("aiv", owners * ops / (seconds * _MS_PER_S)),)


def gdn_preprocess(
    spec: RecurrentKernelSpec, rates: GdnVectorRates, owners: tuple[int, ...],
    offset: int, rows: int, total: int,
) -> LeafStageSpec:
    """Split the declared fused work across waves without rounding away small heads."""
    def share(amount: int) -> int:
        return (offset + rows) * amount // total - offset * amount // total

    norm, gate = share(spec.fused_qk_l2norm_ops), share(spec.fused_gdn_gate_ops)
    # l2norm_fwd_kernel2_loop: convert, square, reduce, rsqrt, scale and export.
    # A K-lane reduction uses K-1 adds and one reciprocal square root.
    dk = spec.gdn.value.dk
    norm_lanes = norm // _GDN_NORM_OPS_PER_LANE
    vectors = norm_lanes // dk
    alu, sfu, casts = gdn_gate_work(1, "bf16", "bf16", "bf16")
    gate_rows = gate // (alu + sfu + casts)
    caps = rates.caps(len(owners), norm + gate, vectors * (dk - 1), vectors + sfu * gate_rows,
                      2 * norm_lanes + casts * gate_rows)
    return LeafStageSpec("normalize_qk_and_compute_gates", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", norm + gate),)),
                         caps=caps, placement=(PipePlacement("aiv", owners),))


def gdn_state_buffer(
    hw: ResolvedHardwareEnv, rates: GdnVectorRates, name: str, read: int, write: int, owners: tuple[int, ...],
) -> LeafStageSpec | None:
    """CopyInState/CopyOutState cast only at a BF16 storage boundary, never between tokens."""
    casts = max(read, write) // _FP32_RECORD_BYTES if read != write else 0
    bank_bytes: tuple[tuple[ExtendedPipeName, int], ...] = (("ub_read_bytes", read), ("ub_write_bytes", write))
    arch = hw.microarch.value
    available = frozenset(pipe for pipe, _ in arch.pipe_rates_per_s)
    terms = tuple(PipeWorkTerm(pipe, size, "bytes") for pipe, size in bank_bytes if size and pipe in available)
    if not terms and not casts:
        return None
    caps = rates.caps(len(owners), casts, casts=casts) + tuple(
        PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(len(owners))) / _MS_PER_S)
        for term in terms
    )
    placement: tuple[PipePlacement, ...] = (PipePlacement("aiv", owners),) if casts else ()
    placement += tuple(PipePlacement(term.pipe, owners) for term in terms)
    work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", casts),) if casts else (), extended=terms)
    return LeafStageSpec(name, work, caps=caps, placement=placement)


def gdn_record_bytes(g: GdnParams) -> int:
    """The replay ABI fixes three FP32 fields, independent of checkpoint pool capacity."""
    return g.hv * (g.dv + g.dk + 1) * _FP32_RECORD_BYTES


def gdn_commit_stages(
    spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv, units: tuple[int, ...],
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """gdn_recoverssm_commit.py flattens (request, layer, head group, V tile).

    The kernel walks compact records backwards before loading the original
    checkpoint. Layers are independent, unlike accepted tokens.
    """
    if not spec.recover_ssm.present or not spec.speculative.present:
        raise ValueError("recover_ssm_commit_linkage_missing")
    params, step, g = spec.recover_ssm.value, spec.speculative.value, spec.gdn.value
    if not step.recover_ssm_enabled:
        return (), 0
    lengths = spec.recover_commit_lengths()
    if (len(lengths) > params.max_num_seqs or any(q < 0 or q > step.verify_width for q in lengths)
            or params.num_layers <= 0 or min(g.hv, g.dk, g.dv) <= 0 or not units):
        raise ValueError("recover_ssm_commit_exceeds_record_capacity")
    if not lengths:
        return (), 0
    if spec.state_dtype not in {DTypeCode.BF16, DTypeAlias.BFLOAT16.value, DTypeCode.FP32, DTypeAlias.FLOAT32.value}:
        raise ValueError("gdn_commit_invalid_state_dtype")
    arch = hw.microarch.value
    aligned = params.align_mode == AlignmentRule.MRV2_ALIGNED.value
    grouped = hw.soc_arch == DeviceArch.A5.value and g.dk == g.dv == _RECOVER_A5_V_TILE and g.hv % _COMMIT_HEAD_TILE == 0
    bh = _COMMIT_HEAD_TILE if grouped else 1
    bk = 1 << (g.dk - 1).bit_length()
    max_v = _RECOVER_A5_V_TILE if hw.soc_arch == DeviceArch.A5.value and not (grouped or aligned) else _RECOVER_V_TILE
    matrices = _COMMIT_BOUNDARY_MATRICES if aligned else _COMMIT_UB_MATRICES
    row_bytes = bh * matrices * bk * _FP32_RECORD_BYTES
    rows = arch.ub_bytes // row_bytes - _COMMIT_HEADROOM_ROWS
    if rows < 1:
        raise ValueError("gdn_commit_insufficient_ub")
    bv = min(max_v, 1 << (rows.bit_length() - 1), 1 << (g.dv - 1).bit_length())
    resident = row_bytes * (bv + _COMMIT_HEADROOM_ROWS)
    layers, slices = params.num_layers, ceil(g.dv / bv)
    per_request = layers * (g.hv // bh) * slices
    # Zero-length requests occupy their PID range but only read commit_len.
    active = sum(q > 0 for q in lengths)
    index_count = 2 + 2 * (aligned or not grouped)  # Source/final, optional boundary index and length.
    metadata = (len(lengths) + active * index_count) * _GDN_INDEX_BYTES
    if active:
        metadata += layers * _COMMIT_TABLE_FIELDS * _COMMIT_TABLE_ITEM_BYTES
    plan = copy_stage("commit_plan", copy_work(metadata, 0), "mte2_aiv", units[:len(lengths) * per_request])
    if not active:
        return (plan,), 0
    jobs = [0] * len(units)
    depths = [0] * len(units)
    for seq, q in enumerate(lengths):
        if q:
            for j in range(min(len(units), per_request)):
                index = (seq * per_request + j) % len(units)
                count = ceil((per_request - j) / len(units))
                jobs[index] += count
                depths[index] += count * q
    owners = tuple(unit for unit, count in zip(units, jobs, strict=True) if count)
    rates = GdnVectorRates.bind(hw)
    state_item = supply_bytes(1, spec.state_dtype)
    state_bytes = active * layers * g.hv * g.dk * g.dv * state_item
    state_elements = bh * bk * bv
    casts = 2 * state_elements * (state_item != _FP32_RECORD_BYTES)
    finish = 2 * state_elements + casts
    # weighted_k, final_decay and a rank-one FMA per accepted record.
    compose = 2 * bh * bk * (bv + 1)
    records = layers * sum(lengths) * gdn_record_bytes(g)
    repeated = layers * sum(lengths) * g.hv * (slices - 1) * (g.dk + 1) * _FP32_RECORD_BYTES
    # Neighboring V tiles reload the same key/decay. Credit L2 only when
    # the active head groups' whole records fit in the cache.
    working = len(owners) * max(lengths) * bh * (g.dk + g.dv + 1) * _FP32_RECORD_BYTES
    hits = repeated if hw.l2_service_bytes_per_s and working <= arch.l2_bytes * arch.l2_effective_fraction else 0
    inputs = ResourceWorkTerms(mte2_aiv_bytes=records + repeated, hbm_read_bytes=records + repeated - hits, l2_bytes=hits)
    extra = params.boundary_ops * layers
    ops = compose * sum(depths) + extra
    effective = ops / (compose * max(depths) + extra / len(owners))
    apply = finish * sum(jobs)
    occupancy = sum(jobs) / max(jobs)
    stripe = g.dk * min(g.dv, bv) * state_item

    def state_stage(reading: bool) -> LeafStageSpec:
        pipe: PipeName = "hbm_r" if reading else "hbm_w"
        metric = "hbm_read_bytes_per_s" if reading else "hbm_write_bytes_per_s"
        nominal = arch.hbm_read_gbps if reading else arch.hbm_write_gbps
        base = hw.primitive_band("P01_datacopy", metric).value_or(nominal * _NS_PER_S)
        indexed = hw.gather_cold_bw(stripe, scatter=True).value_or(base)
        cap = PipeCapTerm(pipe, min(base, indexed) * occupancy / (arch.aiv_count * _MS_PER_S))
        stage = (copy_stage("replay.state_load", copy_work(state_bytes, 0), "mte2_aiv", owners) if reading else
                 copy_stage("replay.checkpoint", copy_work(0, state_bytes), "mte3", owners))
        return replace(stage, caps=(cap,))

    return (
        plan,
        copy_stage("replay.records", inputs, "mte2_aiv", owners),
        LeafStageSpec("replay.compose", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                      placement=(PipePlacement("aiv", owners),), caps=rates.caps(effective, ops)),
        state_stage(True),
        LeafStageSpec("replay.apply", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", apply),)),
                      placement=(PipePlacement("aiv", owners),), caps=rates.caps(occupancy, apply, casts=casts * sum(jobs))),
        state_stage(False),
    ), resident


def gdn_verify_stages(
    spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv, units: tuple[int, ...],
    ports: tuple[TensorPortContract, ...],
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """Paged GDN verification retains each BV x BK stripe and exports only compact records."""
    g = spec.gdn.value
    slots = spec.cache_indices or (EMPTY_SLOT,) * len(spec.lengths)
    rows = tuple((i, q) for i, (q, slot) in enumerate(zip(spec.lengths, slots, strict=True))
                 if q > 0 and (not slot.present or slot.value >= 0))
    if not rows:
        return (), 0
    if min(g.hk, g.hv, g.dk, g.dv) < 1 or g.hv % g.hk or not units:
        raise ValueError("gdn_verify_invalid_geometry")
    if len(rows) > spec.recover_ssm.value.max_num_seqs or any(q > spec.speculative.value.verify_width for _, q in rows):
        raise ValueError("gdn_verify_capacity_exceeded")
    if spec.state_dtype not in {DTypeCode.BF16, DTypeAlias.BFLOAT16.value, DTypeCode.FP32, DTypeAlias.FLOAT32.value}:
        raise ValueError("gdn_verify_invalid_state_dtype")
    large = hw.soc_arch == DeviceArch.A5.value and len(spec.lengths) * g.hv >= _RECOVER_A5_MIN_HEAD_PROGRAMS
    bv = min(1 << (g.dv - 1).bit_length(), _RECOVER_A5_V_TILE if large else _RECOVER_V_TILE)
    bk = 1 << (g.dk - 1).bit_length()
    slices = ceil(g.dv / bv)
    programs = len(rows) * g.hv * slices
    tokens = sum(q for _, q in rows)
    steps = tokens * g.hv * slices
    # Only the head and value stripe are independent. Each program advances
    # a single state for the entire request, prefetching the next Q and K.
    loads = [0] * len(units)
    jobs = [0] * len(units)
    for index, length in rows:
        for tile in range(g.hv * slices):
            owner = (index * g.hv * slices + tile) % len(units)
            loads[owner] += length
            jobs[owner] += 1
    owners = tuple(unit for unit, count in zip(units, jobs, strict=True) if count)
    effective = steps / max(loads)
    act = supply_bytes(1, spec.dtype)
    state = supply_bytes(1, spec.state_dtype)
    resident = (bk * bv + _QK_INPUT_COUNT * bk + bv) * _FP32_RECORD_BYTES + _QK_INPUT_COUNT * bk * act
    arch = hw.microarch.value
    if resident > arch.ub_bytes:
        raise ValueError("gdn_verify_insufficient_ub")
    rates = GdnVectorRates.bind(hw)
    checkpoint = len(rows) * g.hv * g.dk * g.dv * state
    gates = supply_bytes(1, g.gate_dtype) + supply_bytes(1, g.beta_dtype)
    inputs = steps * (_QK_INPUT_COUNT * g.dk * act + gates) + tokens * g.hv * g.dv * act
    # Query offsets include the terminal cursor. Empty rows exit before
    # state_indices, so only rows with work read the page index.
    indices = sum(q > 0 for q in spec.lengths)
    for field, count, width in (("query_start_loc", len(spec.lengths) + 1, _GDN_INDEX_BYTES),
                                ("state_indices", indices, _GDN_INDEX_BYTES),
                                ("A_log", programs, _FP32_RECORD_BYTES), ("dt_bias", programs, _FP32_RECORD_BYTES)):
        for port in ports:
            if port.port_name.removesuffix("_ptr") == field:
                if field in {OperandName.QUERY_START_LOC.value, PhysicalPort.STATE_INDICES.value} and port.dtype not in {DTypeCode.INT32, DTypeCode.INT64}:
                    raise ValueError(f"gdn_verify_invalid_index_dtype:{field}")
                width = supply_bytes(1, port.dtype)
                break
        inputs += count * width
    outputs = tokens * (g.hv * g.dv * act + gdn_record_bytes(g))
    gate_alu, gate_sfu, gate_cast = gdn_gate_work(steps, g.gate_dtype, g.beta_dtype, "fp32")
    # Two norm reductions and two matrix-vector reductions. The two epsilons
    # replace the last additions missing from the K-1 reduction trees.
    reductions = steps * 2 * (bk - 1) * (bv + 1)
    casts = gate_cast + steps * 2 * (bk + bv) * (act != _FP32_RECORD_BYTES)
    casts += programs * bk * bv * (state != _FP32_RECORD_BYTES)
    special = gate_sfu + steps * _QK_INPUT_COUNT + programs
    ops = steps * (_RECOVER_STATE_OPS * bk * bv + (_QK_INPUT_COUNT * _RECOVER_NORM_OPS + 1) * bk)
    ops += gate_alu + casts + special + programs
    peak = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * _NS_PER_S)
    stripe = g.dk * min(g.dv, bv) * state
    cold = min(peak, hw.gather_cold_bw(stripe, scatter=True).value_or(peak))
    active = programs / (max(jobs) * arch.aiv_count)
    load = copy_stage("load_state_tile", copy_work(checkpoint, 0), "mte2_aiv", owners)
    return (
        replace(load, caps=(PipeCapTerm("hbm_r", cold * active / _MS_PER_S),)),
        copy_stage("verify_inputs", copy_work(inputs, 0), "mte2_aiv", owners),
        LeafStageSpec("verify_records", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                      placement=(PipePlacement("aiv", owners),),
                      caps=rates.caps(effective, ops, reductions, special, casts)),
        copy_stage("record_writeback", copy_work(0, outputs), "mte3", owners),
    ), resident


def gdn_decode_waves(
    spec: RecurrentKernelSpec, stage: LeafStageSpec, units: tuple[int, ...], hw: ResolvedHardwareEnv,
    ports: tuple[TensorPortContract, ...],
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """Schedule RecurrentGatedDeltaRule with B*NV core cap, serial intra-core vStep, and measured primitives."""
    spec = gdn_decode_operands(spec, ports)
    gdn = spec.gdn.value
    heads, dk, dv = gdn.hv, gdn.dk, gdn.dv
    rows = active_rows(spec, True)
    if not rows:
        return (), 0
    arch = hw.microarch.value
    arch35 = hw.soc_arch == "A5"
    state_item = supply_bytes(1, spec.state_dtype)
    act_item = supply_bytes(1, spec.dtype)
    gate_item = supply_bytes(1, gdn.gate_dtype)
    beta_item = supply_bytes(1, gdn.beta_dtype)
    v_step, ub_peak = gdn_decode_tile(spec, hw)
    a_dk = align_up(dk, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    a_dv = align_up(dv, GDN_DECODE_VECTOR_LANE_ALIGNMENT)

    load_band = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    store_band = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    rates = GdnVectorRates.bind(hw)
    flag_in_ms = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0) / _NS_PER_MS
    flag_out_ms = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0) / _NS_PER_MS
    barrier_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier_band.value if barrier_band.found else (_NS_PER_S / arch.clock_hz if arch.clock_hz else 0.0)
    barrier_ms = barrier_ns / _NS_PER_MS
    compute_barriers = _GDN_ARCH35_COMPUTE_BARRIERS if arch35 else _GDN_ARCH22_COMPUTE_BARRIERS

    def dma_stage(
        name: str, amount: int, direction: Literal["read", "write"], owners: tuple[int, ...],
        *, state_row: int = 0,
    ) -> LeafStageSpec:
        reading = direction == "read"
        pipe: PipeName = "mte2_aiv" if reading else "mte3"
        band = load_band if reading else store_band
        caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(pipe, band.value * len(owners) / _MS_PER_S),) if band.found else ()
        if state_row:
            hbm: PipeName = "hbm_r" if reading else "hbm_w"
            metric = "hbm_read_bytes_per_s" if reading else "hbm_write_bytes_per_s"
            peak = arch.hbm_read_gbps if reading else arch.hbm_write_gbps
            base = hw.primitive_band("P01_datacopy", metric).value_or(peak * _NS_PER_S)
            indexed = hw.gather_cold_bw(state_row, scatter=True).value_or(base)
            caps += (PipeCapTerm(hbm, min(base, indexed) * len(owners) / (arch.aiv_count * _MS_PER_S)),)
        work = copy_work(amount, 0) if reading else copy_work(0, amount)
        return replace(
            copy_stage(name, work, pipe, owners),
            caps=caps,
            latency_ms=flag_in_ms if reading else flag_out_ms,
        )

    stages = [gdn_index_load(spec, ports, units, fla=False)]
    seen_core_batch: set[tuple[int, int]] = set()
    lengths = tuple(length for length, _ in rows)
    queues = gdn_head_queues(lengths, heads, len(units), arch35=arch35)
    total_head_tokens = heads * sum(lengths)
    completed = 0
    base_tile_overhead = gdn_decode_token_vector_ops(a_dk, a_dv, 0)
    for no in range(max(map(len, queues))):
        wave_tasks = tuple((queue[no], lengths[queue[no]]) for queue in queues if no < len(queue))
        owners = tuple(units[i] for i, queue in enumerate(queues) if no < len(queue))
        wave_tokens = sum(seq_len for _, seq_len in wave_tasks)
        gb_owners: list[int] = []
        if not arch35:
            # Arch22 CopyInGamaBeta loads the full NV width once per (AIV, batch),
            # amplifying gamma+beta traffic by NV when heads spread across cores.
            gb_bytes = 0
            for owner, (batch_i, seq_len) in zip(owners, wave_tasks, strict=True):
                if (owner, batch_i) not in seen_core_batch:
                    seen_core_batch.add((owner, batch_i))
                    gb_owners.append(owner)
                    gb_bytes += seq_len * heads * (gate_item + beta_item)
            if gb_owners and gb_bytes:
                stages.append(dma_stage(f"{stage.stage_id}.{no}.gama_beta_load", gb_bytes, "read", tuple(gb_owners)))
            qkv_bytes = wave_tokens * (_QK_INPUT_COUNT * dk + dv) * act_item
        else:
            qkv_bytes = wave_tokens * ((_QK_INPUT_COUNT * dk + dv) * act_item + gate_item + beta_item)
        stages.append(dma_stage(f"{stage.stage_id}.{no}.qkv_load", qkv_bytes, "read", owners))

        if spec.gdn_decode_preprocess_work():
            preprocess = gdn_preprocess(spec, rates, owners, completed, wave_tokens, total_head_tokens)
            stages.append(replace(preprocess, stage_id=f"{stage.stage_id}.{no}.prepare"))
            completed += wave_tokens
        max_seq = max(seq_len for _, seq_len in wave_tasks)
        for v_idx, v_start in enumerate(range(0, dv, v_step)):
            tile_v = min(v_step, dv - v_start)
            tile_state_bytes = supply_bytes(dk * tile_v, spec.state_dtype)
            first_tile = v_idx == 0
            v_prefix = f"{stage.stage_id}.{no}.v{v_idx}"
            # State read is constant 1x per sequence (split across intra-core vStep tiles).
            stages.append(dma_stage(
                f"{v_prefix}.state_load", len(owners) * tile_state_bytes, "read", owners,
                state_row=tile_state_bytes,
            ))
            ub_load = gdn_state_buffer(
                hw, rates, f"{v_prefix}.state_ub_load",
                len(owners) * a_dk * tile_v * state_item,
                len(owners) * a_dk * tile_v * _FP32_RECORD_BYTES,
                owners,
            )
            if ub_load is not None:
                stages.append(ub_load)

            per_head_tile_ops = (
                gdn_decode_token_vector_ops(a_dk, a_dv, tile_v)
                - (0 if first_tile else base_tile_overhead)
            )
            for step_i in range(max_seq):
                active = tuple(owner for owner, (_, q) in zip(owners, wave_tasks, strict=True) if q > step_i)
                t_prefix = f"{v_prefix}.t{step_i}"
                ops = len(active) * per_head_tile_ops
                reduction = len(active) * 2 * (a_dk - 1) * tile_v
                decay = len(active) * a_dk if arch35 else sum(owner in gb_owners for owner in active) * heads
                special = decay if first_tile else 0
                casts = len(active) * (((_QK_INPUT_COUNT * a_dk + a_dv) if first_tile else 0) + tile_v)
                stages.append(LeafStageSpec(
                    f"{t_prefix}.compute", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                    latency_ms=compute_barriers * barrier_ms, caps=rates.caps(len(active), ops, reduction, special, casts),
                    placement=(PipePlacement("aiv", active),),
                ))
                out_bytes = len(active) * supply_bytes(tile_v, spec.dtype)
                stages.append(dma_stage(f"{t_prefix}.output", out_bytes, "write", active))
                ub_store = gdn_state_buffer(
                    hw, rates, f"{t_prefix}.state_ub_store",
                    len(active) * a_dk * tile_v * _FP32_RECORD_BYTES,
                    len(active) * a_dk * tile_v * state_item,
                    active,
                )
                if ub_store is not None:
                    stages.append(ub_store)
                # State write is constant T_q x per sequence (unconditional per token).
                stages.append(dma_stage(f"{t_prefix}.state_store", len(active) * tile_state_bytes, "write", active,
                                        state_row=tile_state_bytes))
    return tuple(stages), ub_peak


def decode_waves(
    spec: RecurrentKernelSpec, stage: LeafStageSpec, units: tuple[int, ...], hw: ResolvedHardwareEnv,
    *, records: bool = False,
) -> tuple[LeafStageSpec, ...]:
    """Place one head task per AIV and retain each ragged cohort's service width."""
    replay = spec.variant == "recover_ssm_commit"
    if spec.gdn.present:
        heads, dk, dv = spec.gdn.value.hv, spec.gdn.value.dk, spec.gdn.value.dv
        warm, save = spec.gdn.value.use_initial_state, spec.gdn.value.output_final_state
    elif spec.kda.present:
        heads, dk, dv = spec.kda.value.heads, spec.kda.value.dk, spec.kda.value.dv
        warm, save = spec.kda.value.has_initial_state, spec.kda.value.inplace_final_state
    else:
        raise ValueError("recurrent_decode_geometry_missing")
    rows = (tuple((length, True) for length in spec.recover_commit_lengths() if length > 0)
            if replay else active_rows(spec, warm))
    head_tokens = heads * sum(length for length, _ in rows)
    layers = spec.recover_ssm.value.num_layers if replay else 1
    state_per_head = layers * supply_bytes(heads * dk * dv, spec.state_dtype) / heads
    input_state = heads * sum(initial for _, initial in rows) * state_per_head
    checkpoint_per_token = save and spec.speculative.present and not (records or replay)
    terminal_state = replay or (save and not records and not checkpoint_per_token)
    terminal_write = len(rows) * heads * state_per_head if terminal_state else 0
    input_per_token = (stage.work.hbm_read_bytes - input_state) / head_tokens
    kda_records = records and spec.kda.present
    terminal_output = supply_bytes(dv, spec.dtype) if kda_records else 0
    output_rows = head_tokens - len(rows) * heads if kda_records else head_tokens
    output_bytes = stage.work.hbm_write_bytes - terminal_write - len(rows) * heads * terminal_output
    output_per_token = output_bytes / output_rows if output_rows else 0
    # Replay scales the initial state once before applying the accepted prefix.
    replay_init_ops = 2 * dk * dv * layers if replay else 0
    ops_per_token = (stage.work.total_aiv_ops - len(rows) * heads * replay_init_ops) / head_tokens
    arch22_kda = hw.soc_arch == "A3" and spec.variant == "kda_recurrent_decode" and spec.kda.present
    alu_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0
    reduce_rate = hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0
    load_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0) if arch22_kda else 0.0
    store_rate = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0

    def state_transfer(name: str, direction: Literal["read", "write"], owners: tuple[int, ...]) -> LeafStageSpec:
        amount = len(owners) * state_per_head
        reading = direction == "read"
        pipe: PipeName = "mte2_aiv" if reading else "mte3"
        rate = load_rate if reading else store_rate
        copy = copy_stage(name, copy_work(amount, 0) if reading else copy_work(0, amount), pipe, owners)
        return replace(copy, caps=(PipeCapTerm(pipe, rate / _MS_PER_S, "per_aiv"),)) if rate else copy

    stages: list[LeafStageSpec] = []
    aiv_count = len(units)
    for start in range(0, len(rows) * heads, aiv_count):
        no = start // aiv_count
        wave = tuple(rows[task // heads] for task in range(start, min(start + aiv_count, len(rows) * heads)))
        owners = units[:len(wave)]
        warm_owners = tuple(owner for owner, (_, initial) in zip(owners, wave, strict=True) if initial)
        if warm_owners:
            stages.append(state_transfer(f"{stage.stage_id}.{no}.state_load", "read", warm_owners))
        previous = 0
        for end in sorted({length for length, _ in wave}):
            active = tuple(owner for owner, (length, _) in zip(owners, wave, strict=True) if length > previous)
            tokens = (end - previous) * len(active)
            prefix = f"{stage.stage_id}.{no}.{previous}"
            stages.append(copy_stage(f"{prefix}.input", copy_work(tokens * input_per_token, 0), "mte2_aiv", active))
            ops = tokens * ops_per_token + (len(active) * replay_init_ops if previous == 0 else 0)
            caps: tuple[PipeCapTerm, ...] = ()
            if alu_rate > 0 and reduce_rate > 0:
                dot_reductions = 2 * tokens * dv * (dk - 1)
                service_s = (ops - dot_reductions) / alu_rate + dot_reductions / reduce_rate
                caps = (PipeCapTerm("aiv", ops * len(active) / (service_s * _MS_PER_S)),)
            stages.append(LeafStageSpec(
                f"{prefix}.update",
                ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                caps=caps,
                placement=(PipePlacement("aiv", active),),
            ))
            final_rows = sum(length == end for length, _ in wave) if kda_records else 0
            output = (tokens - final_rows) * output_per_token + final_rows * terminal_output
            if output:
                stages.append(copy_stage(f"{prefix}.output", copy_work(0, output), "mte3", active))
            previous = end
        if terminal_state:
            stages.append(state_transfer(f"{stage.stage_id}.{no}.checkpoint", "write", owners))
    return tuple(stages)
