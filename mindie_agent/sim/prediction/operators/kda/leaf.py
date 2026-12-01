# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed Kimi Delta Attention physics over rank-local sequence and head geometry."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import KdaCallerAbi, KdaParams, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

# Recurrent operands stay floating point even when the projections use quantized weights.
_ACTIVATION = {
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
    "w8a8": "bf16", "int8": "bf16", "fp8": "bf16", "fp8_e4m3": "bf16",
    "fp8_e5m2": "bf16", "mxfp4": "bf16", "mxfp8": "bf16",
}
_BYTES = {"bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2, "fp32": 4, "float32": 4}
_VARIANTS = frozenset({"kda_prepare", "kda_chunk_prefill", "kda_recurrent_decode", "kda_state_gather_scatter"})


def beta_contract(
    caller_variant: Literal["glm", "kimi", "generic"], activation_dtype: str, *,
    use_sigmoid: bool, beta_dtype: str,
) -> tuple[bool, str]:
    """Resolve the recurrent beta operand at the caller boundary."""
    if caller_variant == KdaCallerAbi.PREPROCESSED_FP32:
        return False, "fp32"
    if caller_variant == KdaCallerAbi.ACTIVATION_SIGMOID:
        return True, activation_dtype
    return use_sigmoid, beta_dtype


def _work(*, read=0, write=0, vector=0, cube=0, dtype="bf16", mte1=0, fixpipe=0):
    return ResourceWorkTerms(
        aic_flops=((dtype, cube),) if cube else (),
        aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=mte1, mte2_aic_bytes=read if cube else 0,
        mte2_aiv_bytes=0 if cube else read, mte3_bytes=write,
        fixpipe_bytes=fixpipe, hbm_read_bytes=read, hbm_write_bytes=write,
    )


def _sum_work(work: Iterable[ResourceWorkTerms]) -> ResourceWorkTerms:
    terms = tuple(work)
    cube = Counter()
    vector = Counter()
    for term in terms:
        for dtype, amount in term.aic_flops:
            cube[dtype] += amount
        for dtype, amount in term.aiv_ops_by_dtype:
            vector[dtype] += amount
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()), aiv_ops_by_dtype=tuple(vector.items()),
        aiv_ops=sum(term.aiv_ops for term in terms),
        mte1_bytes=sum(term.mte1_bytes for term in terms),
        mte2_aic_bytes=sum(term.mte2_aic_bytes for term in terms),
        mte2_aiv_bytes=sum(term.mte2_aiv_bytes for term in terms),
        mte3_bytes=sum(term.mte3_bytes for term in terms),
        fixpipe_bytes=sum(term.fixpipe_bytes for term in terms),
        hbm_read_bytes=sum(term.hbm_read_bytes for term in terms),
        hbm_write_bytes=sum(term.hbm_write_bytes for term in terms),
    )


def _state_reads(spec: RecurrentKernelSpec, p: KdaParams) -> int:
    initial = spec.has_initial_state or (p.has_initial_state,) * len(spec.lengths)
    slots = spec.cache_indices or (0,) * len(spec.lengths)
    return sum(bool(rows and present and slot is not None and slot >= 0)
               for rows, present, slot in zip(spec.lengths, initial, slots, strict=True))


def _gate_work(p: KdaParams, rows: int, tasks: int) -> tuple[int, int]:
    """The fused gate applies bias, sigmoid/softplus and A-log transformation."""
    if not p.use_gate_in_kernel:
        return 0, 0
    aux = tasks * 4 * (p.has_a_log + p.dk * p.has_dt_bias)
    ops = rows * p.dk * ((7 if p.safe_gate else 4) + p.has_dt_bias)
    return aux, ops + 3 * tasks * p.has_a_log


def _decode(spec: RecurrentKernelSpec, p: KdaParams, dtype, elem: int, abi: ResolvedAbiCapability):
    tokens = sum(spec.lengths)
    tasks = sum(length > 0 for length in spec.lengths) * p.heads
    rows = tokens * p.heads
    k, v = p.dk, p.dv
    state = k * v * _BYTES[spec.state_dtype]
    recover = spec.speculative is not None and spec.speculative.recover_ssm_enabled
    # RecoverSSM verify can explicitly request raw beta on a Kimi caller.
    kimi_abi = abi.implementation_id == "kda_recurrent_fp32_preprocessed_beta"
    caller = "kimi" if kimi_abi else p.caller_variant
    sigmoid, beta_dtype = (p.use_beta_sigmoid, p.beta_dtype) if recover else beta_contract(
        caller, dtype, use_sigmoid=p.use_beta_sigmoid, beta_dtype=p.beta_dtype,
    )
    beta_count = rows if (p.is_beta_headwise or p.caller_variant != "generic"
                          or abi.implementation_id.startswith("kda_recurrent_")) else rows * v
    gate_read, gate_ops = _gate_work(p, rows, tasks)
    normalize = p.use_qk_l2norm_in_kernel or "kda_in_kernel_l2norm" in abi.active_feature_flags
    qkv = tokens * (2 * p.key_heads * k + p.heads * v) * elem
    read = qkv + rows * k * _BYTES[p.gate_dtype] + gate_read + beta_count * _BYTES[beta_dtype]
    read += _state_reads(spec, p) * p.heads * state
    # RecoverSSM records the FP32 correction and the two activation-precision K/G rows.
    recover_rows = sum(q for q in spec.lengths if recover and q > 1) * p.heads
    recover_tasks = sum(recover and q > 1 for q in spec.lengths) * p.heads
    state_rows = rows - recover_rows if p.inplace_final_state else tasks - recover_tasks
    write = rows * v * elem + state_rows * state + recover_rows * (4 * v + 2 * k * elem)
    prep = rows * ((6 + 6 * normalize) * k + v) + gate_ops + 2 * beta_count * sigmoid
    yield "load_operands", _work(read=read)
    yield "prepare_vectors", _work(vector=prep)
    wy_lengths = tuple(length for length in spec.lengths if p.wy_cube_verify and 2 <= length <= 8)
    wy_tokens = sum(wy_lengths) * p.heads
    direct_rows = rows - wy_tokens
    direct_tasks = tasks - len(wy_lengths) * p.heads
    yield "recurrent_update", _work(vector=direct_tasks * k * v + direct_rows * (8 * k + 1) * v)
    if wy_lengths:
        pairs = sum(q * (q - 1) // 2 for q in wy_lengths) * p.heads
        squares = sum(q * q for q in wy_lengths) * p.heads
        cast = len(wy_lengths) * p.heads * k * v if state == 4 * k * v else 0
        yield "wy_prepare", _work(vector=cast + 4 * squares * k + 4 * pairs + wy_tokens * (4 * k + v))
        yield "wy_state_products", _work(
            cube=4 * wy_tokens * k * v, dtype=dtype,
            mte1=(2 * wy_tokens * k + 2 * len(wy_lengths) * p.heads * k * v) * elem,
            fixpipe=2 * wy_tokens * v * 4,
        )
        yield "wy_epilogue", _work(vector=4 * (squares + wy_tokens) * v)
    yield "publish", _work(write=write)


def _prepare(p: KdaParams, dtype, elem: int, rows: int, chunks: int, pairs: int):
    k, v = p.dk, p.dv
    gate_read, gate_ops = _gate_work(p, rows, chunks)
    gate_bytes = rows * k * 4
    yield "gate_prefix", _work(read=rows * k * _BYTES[p.gate_dtype] + gate_read,
                               write=gate_bytes, vector=gate_ops + (rows - chunks) * k)
    # The triangular KKT and QK products share the materialized gate prefix.
    scores = pairs * 4
    operand_bytes = (2 * rows + 2 * pairs) * k * elem
    yield "causal_scores", _work(
        read=2 * rows * k * elem + gate_bytes, cube=4 * pairs * k,
        dtype=dtype, mte1=operand_bytes, fixpipe=2 * scores, write=2 * scores,
    )
    # Forward substitution performs a multiply/subtract for each strict predecessor.
    strict_pairs = pairs - rows
    yield "wy_factors", _work(read=scores + rows * (k + v) * elem + rows * _BYTES[p.beta_dtype],
                              write=rows * (k + v) * elem,
                              vector=2 * strict_pairs * (k + v) + rows * (k + v))


def _prefill(spec: RecurrentKernelSpec, p: KdaParams, dtype, elem: int):
    rows = sum(spec.lengths) * p.heads
    full, tail = zip(*(divmod(length, p.chunk_size) for length in spec.lengths), strict=True) if spec.lengths else ((), ())
    chunks = (sum(full) + sum(size > 0 for size in tail)) * p.heads
    pairs = (sum(full) * p.chunk_size * (p.chunk_size + 1) // 2
             + sum(size * (size + 1) // 2 for size in tail)) * p.heads
    yield from _prepare(p, dtype, elem, rows, chunks, pairs)
    if spec.variant == "kda_prepare":
        return
    k, v = p.dk, p.dv
    state = k * v * _BYTES[spec.state_dtype]
    yield "load_state", _work(read=_state_reads(spec, p) * p.heads * state)
    yield "chunk_state_products", _work(
        read=rows * (2 * k + v) * elem,
        cube=4 * rows * k * v, dtype=dtype,
        mte1=(rows * (2 * k + v) + chunks * k * v) * elem,
        fixpipe=(rows * v + chunks * k * v) * 4,
    )
    yield "chunk_state_update", _work(vector=rows * v + chunks * (2 * k + 2 * k * v))
    yield "chunk_output", _work(
        read=4 * pairs + rows * (k + v) * elem, cube=2 * (rows * k + pairs) * v,
        dtype=dtype, mte1=(rows * (k + v) + chunks * k * v + pairs) * elem,
        fixpipe=rows * v * 4, write=rows * v * elem + sum(q > 0 for q in spec.lengths) * p.heads * state,
    )


def _stages(spec: RecurrentKernelSpec, p: KdaParams, dtype, abi: ResolvedAbiCapability):
    elem = _BYTES[dtype]
    if spec.variant == "kda_state_gather_scatter":
        state = p.heads * p.dk * p.dv * _BYTES[spec.state_dtype]
        yield "gather", _work(read=_state_reads(spec, p) * state)
        yield "scatter", _work(write=sum(q > 0 for q in spec.lengths) * state)
    elif spec.variant == "kda_recurrent_decode":
        yield from _decode(spec, p, dtype, elem, abi)
    else:
        yield from _prefill(spec, p, dtype, elem)


@dataclass(frozen=True, slots=True)
class KdaLeaf:
    """Build a local KDA DAG from the resolved ABI and L0 recurrent spec."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        if spec.kind != "recurrent" or spec.variant not in _VARIANTS or spec.kda is None:
            raise ValueError(f"kda_recurrent_spec_required:{op.occurrence_key}")
        if op.hccl_group is not None:
            raise ValueError(f"kda_collectives_require_separate_occurrence:{op.occurrence_key}")
        p = spec.kda
        if min(p.heads, p.key_heads, p.dk, p.dv, p.chunk_size) <= 0 or p.heads % p.key_heads:
            raise ValueError(f"kda_invalid_head_geometry:{op.occurrence_key}")
        if any(q < 0 for q in spec.lengths):
            raise ValueError(f"kda_negative_sequence_length:{op.occurrence_key}")
        dtype = _ACTIVATION[spec.dtype]
        abi = op.abi_binding
        work = tuple(_stages(spec, p, dtype, abi)) if any(spec.lengths) else ()
        # P03 contributes a setup for each distinct Cube-to-vector handoff.
        setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns")
        stages = tuple(
            LeafStageSpec(name, terms, latency_ms=(setup_ns or 0.0) * 1e-6 if terms.fixpipe_bytes else 0.0,
                          stream_id=op.stream_id)
            for name, terms in work if terms != ResourceWorkTerms()
        )
        total = _sum_work(stage.work for stage in stages)
        edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages))
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes, hbm_read_bytes=int(total.hbm_read_bytes),
            hbm_write_bytes=int(total.hbm_write_bytes), l2_miss_bytes=int(total.total_hbm_bytes),
        )
        cube = sum(n / (hw.native_cube_peak_tflops(d) * 1e6) for d, n in total.aic_flops)
        vector = total.vector_time_us(dict(hw.vector_peaks_tflops))
        arch = hw.microarch
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        read_us = total.hbm_read_bytes / (read_rate * 1000)
        write_us = total.hbm_write_bytes / (write_rate * 1000)
        hbm = max(read_us + alpha * write_us, write_us + alpha * read_us)
        compute = max(cube, vector)
        capture = op.capture_eligibility or CaptureEligibility(False, "eager", "device_kernel")
        core_type = "MIX" if cube and vector else "AIC" if cube else "AIV"
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, core_type, capture,
            TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
            op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges, memory_delta=memory,
        )


KDA_DESCRIPTOR = LeafKernelDescriptor(
    "kda", frozenset({"recurrent"}),
    frozenset({
        "kda_recurrent_raw_beta", "kda_recurrent_fp32_preprocessed_beta", "kda_chunk_fla",
        "vllm_ascend_recurrent_kda_arch22", "vllm_ascend_recurrent_kda_arch35",
        "vllm_ascend_fla_kda_recurrent", "vllm_ascend_kda_in_kernel_gates",
        "vllm_ascend_kda_chunk_state", "vllm_ascend_kda_chunk_prepare_state",
    }),
    KdaLeaf(),
    declared_feature_flags=frozenset({"kda_in_kernel_l2norm", "kda_pcp_head_sharding"}),
    upstream_sources=("vllm_ascend/ops/kimi_kda.py", "vllm_ascend/ops/triton/kda/kda.py"),
)
