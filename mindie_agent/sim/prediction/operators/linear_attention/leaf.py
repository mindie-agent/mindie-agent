# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed Gated DeltaNet execution programs for the canonical leaf registry."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    SpeculativeStepContract,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import GdnParams, RecoverSsmParams, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import align_up, dtype_bytes

_CUBE_TILE = 16
_WY_MIN_ROWS = 2
_WY_MAX_ROWS = 8


def _bytes(elements: int, dtype: str) -> int:
    # Each MX block has its own full scale byte, including a partial tail block.
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1"}:
        return ceil(elements / 32) + ceil(elements / 2)
    if dtype in {"mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / 32) + elements
    return ceil(elements * dtype_bytes(dtype))


def _matrix_dtype(
    spec: RecurrentKernelSpec, gdn: GdnParams, hw: ResolvedHardwareEnv
) -> ComputePrecision:
    if gdn.fp32_mmad_mode and "hf32" in hw.microarch.native_matrix_dtypes:
        return "hf32"
    if spec.dtype in {"fp16", "float16"}:
        return "fp16"
    # GDN cube operands use 16-bit contractions after unpacking quantized projections.
    return "bf16"


def _vector(ops: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)) if ops else ResourceWorkTerms()


def _load(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(hbm_read_bytes=size, mte2_aiv_bytes=size)


def _store(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(hbm_write_bytes=size, mte3_bytes=size)


def _cube(
    dtype: ComputePrecision, flops: int, operands: int, accumulators: int
) -> ResourceWorkTerms:
    width = 4 if dtype == "hf32" else 2
    return ResourceWorkTerms(
        aic_flops=((dtype, flops),), mte1_bytes=operands * width, fixpipe_bytes=accumulators * 4
    )


def _total(runs) -> ResourceWorkTerms:
    cube: Counter[ComputePrecision] = Counter()
    vector: Counter[ComputePrecision] = Counter()
    mte1 = mte2 = mte3 = fixpipe = reads = writes = 0
    for stage, repeats in runs:
        work = stage.work
        for dtype, flops in work.aic_flops:
            cube[dtype] += flops * repeats
        for dtype, ops in work.aiv_ops_by_dtype:
            vector[dtype] += ops * repeats
        mte1 += work.mte1_bytes * repeats
        mte2 += work.mte2_aiv_bytes * repeats
        mte3 += work.mte3_bytes * repeats
        fixpipe += work.fixpipe_bytes * repeats
        reads += work.hbm_read_bytes * repeats
        writes += work.hbm_write_bytes * repeats
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()),
        aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=mte1,
        mte2_aiv_bytes=mte2,
        mte3_bytes=mte3,
        fixpipe_bytes=fixpipe,
        hbm_read_bytes=reads,
        hbm_write_bytes=writes,
    )


def _chain(stages: tuple[LeafStageSpec, ...]) -> tuple[SyncEdge, ...]:
    return tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages))


@dataclass(frozen=True, slots=True)
class _GdnWork:
    spec: RecurrentKernelSpec
    gdn: GdnParams
    cube_dtype: ComputePrecision
    resident_ports: frozenset[str]

    @property
    def state_bytes(self) -> int:
        return _bytes(self.gdn.dk * self.gdn.dv, self.spec.state_dtype) * self.gdn.hv

    def inputs(self, rows: int, *, grouped: bool) -> int:
        g = self.gdn
        q_heads, k_heads = (g.hq, g.hk) if grouped else (g.hv, g.hv)
        tensors = (
            ("q", g.dk * q_heads, self.spec.dtype),
            ("k", g.dk * k_heads, self.spec.dtype),
            ("v", g.dv * g.hv, self.spec.dtype),
            ("gate", g.hv, g.gate_dtype),
            ("beta", g.hv, g.beta_dtype),
        )
        return rows * sum(
            _bytes(width, dtype)
            for name, width, dtype in tensors
            if name not in self.resident_ports
        )

    def conversion_ops(self, rows: int, *, grouped: bool) -> int:
        if self.spec.dtype in {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"}:
            return 0
        g = self.gdn
        key_heads = g.hq + g.hk if grouped else 2 * g.hv
        return rows * (key_heads * g.dk + g.hv * g.dv)

    def chunk(
        self,
        rows: int,
        initial: bool,
        publish: bool,
        *,
        count: int,
        fixpipe_setup_ms: float,
        paired_sync_ms: float,
    ) -> WavePhaseSpec:
        g = self.gdn
        t, k, v = (align_up(dim, _CUBE_TILE) for dim in (rows, g.dk, g.dv))
        h = g.hv * count
        # Prepare K K^T and WY (W, U), advance with W H and K^T ΔV,
        # then compute Q H, Q K^T and A ΔV. Each product has its own FixPipe transfer.
        prepare = _cube(
            self.cube_dtype,
            2 * h * (t * t * k + t * t * (k + v)),
            h * (2 * t * k + 2 * t * t + t * (k + v)),
            h * (t * t + t * (k + v)),
        )
        state = _cube(
            self.cube_dtype,
            2 * h * t * k * v * (initial + publish),
            h * ((t * k + k * v) * initial + (t * k + t * v) * publish),
            h * (t * v * initial + k * v * publish),
        )
        output = _cube(
            self.cube_dtype,
            2 * h * (t * t * (k + v) + t * k * v * initial),
            h * (2 * t * k + t * t + t * v + (t * k + k * v) * initial),
            h * (t * t + t * v * (1 + initial)),
        )
        pairs = rows * (rows - 1) // 2
        # Strict triangular solve: row i eliminates i prior rows, with i(i−1)/2 FMAs.
        solve = rows * (rows - 1) * (rows - 2) // 3
        gate = (rows - 1) + 3 * pairs + rows * (g.dk + g.dv)
        transition = rows * g.dv * (1 + initial) + (2 * g.dk * g.dv if publish else 0)
        epilogue = 3 * pairs + rows * g.dv * (1 + initial)
        stored_chunk = _bytes(g.dk * g.dv, g.stored_chunk_state_dtype) * g.hv
        writes = _bytes(g.hv * g.dv, self.spec.dtype) * rows
        writes += stored_chunk if g.save_intermediate_state and publish else 0
        writes += _bytes(rows * rows, self.spec.dtype) * g.hv if g.save_matrices else 0
        stages = (
            LeafStageSpec("load_chunk", _load(self.inputs(rows, grouped=True) * count)),
            LeafStageSpec(
                "gate_scan", _vector(gate * h + self.conversion_ops(rows, grouped=True) * count)
            ),
            LeafStageSpec("wy_products", prepare, latency_ms=fixpipe_setup_ms),
            LeafStageSpec(
                "triangular_solve", _vector((solve + 2 * pairs) * h), latency_ms=paired_sync_ms
            ),
            LeafStageSpec(
                "state_products", state, latency_ms=fixpipe_setup_ms if state.total_aic_flops else 0
            ),
            LeafStageSpec("state_update", _vector(transition * h)),
            LeafStageSpec("output_products", output, latency_ms=fixpipe_setup_ms),
            LeafStageSpec("output_epilogue", _vector(epilogue * h)),
            LeafStageSpec("store_chunk", _store(writes * count)),
        )
        # A following chunk may load early, while its state product needs the prior update.
        edges = (*_chain(stages), SyncEdge("state_update", "state_products", "loop_lag", 1))
        return WavePhaseSpec("chunk", stages, edges)

    def decode(
        self,
        requests: tuple[tuple[int, bool, bool], ...],
        recover: RecoverSsmParams | None,
        *,
        wy: bool,
        hw: ResolvedHardwareEnv,
    ) -> tuple[LeafStageSpec, ...]:
        g = self.gdn
        k, v = align_up(g.dk, _CUBE_TILE), align_up(g.dv, _CUBE_TILE)
        record = self.record_bytes(recover) if recover else 0
        reads = sum(
            self.inputs(q, grouped=False) + self.state_bytes * initial for q, initial, _ in requests
        )
        writes = 0
        vector = epilogue = 0
        cube_flops = operands = accumulators = 0
        for q, initial, publish in requests:
            writes += q * _bytes(g.hv * g.dv, self.spec.dtype)
            if recover and q > 1:
                writes += q * record
                writes += self.state_bytes if recover.single_checkpoint and publish else 0
            elif publish:
                writes += q * self.state_bytes
            vector += self.conversion_ops(q, grouped=False)
            vector += k * g.dv * g.hv if initial and dtype_bytes(self.spec.state_dtype) < 4 else 0
            if wy and _WY_MIN_ROWS <= q <= _WY_MAX_ROWS:
                t = align_up(q, _CUBE_TILE)
                cube_flops += 4 * t * k * v * g.hv
                operands += 2 * (t * k + k * v) * g.hv
                accumulators += 2 * t * v * g.hv
                vector += g.hv * (q * (10 * k + v) + 4 * q * q * k + 2 * q * (q - 1))
                epilogue += g.hv * (4 * q * q * v + 4 * q * v)
            else:
                # Two state contractions, one decay, one rank-one FMA, delta, and casts.
                vector += q * g.hv * ((2 * (2 * k - 1) + 4 * k + 3) * g.dv + 6 * k + v)
        stages = [
            LeafStageSpec("load_recurrence", _load(reads)),
            LeafStageSpec("prepare_recurrence", _vector(vector)),
        ]
        if cube_flops:
            stages.append(
                LeafStageSpec(
                    "wy_cube",
                    _cube(self.cube_dtype, cube_flops, operands, accumulators),
                    latency_ms=(hw.primitive_band("P03_fixpipe", "setup_ns") or 0) / 1e6,
                )
            )
            stages.append(LeafStageSpec("wy_epilogue", _vector(epilogue)))
        stages.append(LeafStageSpec("store_recurrence", _store(writes)))
        return tuple(stages)

    def record_bytes(self, recover: RecoverSsmParams) -> int:
        # The Qwen GDN record holds the value correction, key and one scalar decay in FP32.
        return recover.record_bytes_per_token or (self.gdn.dk + self.gdn.dv + 1) * 4 * self.gdn.hv


def _requests(spec: RecurrentKernelSpec, gdn: GdnParams) -> tuple[tuple[int, bool, bool], ...]:
    initial = spec.has_initial_state or (gdn.use_initial_state,) * len(spec.lengths)
    slots = spec.cache_indices or (None,) * len(spec.lengths)
    return tuple(
        (q, bool(seed), gdn.output_final_state)
        for q, seed, slot in zip(spec.lengths, initial, slots, strict=True)
        if q and (slot is None or slot >= 0)
    )


def _prefill(
    calc: _GdnWork, requests, chunk: int, hw: ResolvedHardwareEnv, stream: StreamOverlapContract
):
    initial = sum(calc.state_bytes for _, seed, _ in requests if seed)
    final = sum(calc.state_bytes for _, _, publish in requests if publish)
    profiles = Counter(requests)
    waves = []
    setup = (hw.primitive_band("P03_fixpipe", "setup_ns") or 0) / 1e6
    sync = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns") or 0) / 1e6
    for (length, seed, publish), count in profiles.items():
        chunks = (length + chunk - 1) // chunk
        tail = length - (chunks - 1) * chunk
        phases = (
            ((tail, seed, publish, 1),)
            if chunks == 1
            else (
                (chunk, seed, True, 1),
                (chunk, True, True, chunks - 2),
                (tail, True, publish, 1),
            )
        )
        for rows, has_state, write_state, repeats in phases:
            if repeats:
                phase = calc.chunk(
                    rows,
                    has_state,
                    write_state,
                    count=count,
                    fixpipe_setup_ms=setup,
                    paired_sync_ms=sync,
                )
                # This phase represents the aggregate of all heads with this request shape.
                waves.append(TileWaveSpec(len(waves), (0,), (phase,), wave_repeats=repeats))
    # Reads precede the waves, while final bank stores follow the last update.
    reads = (
        (LeafStageSpec("load_initial_state", _load(initial), stream_id=stream.stream_id),)
        if initial
        else ()
    )
    if final:
        phase = WavePhaseSpec("publish", (LeafStageSpec("store_final_state", _store(final)),))
        waves.append(TileWaveSpec(len(waves), (0,), (phase,), slots_depth=1))
    return reads, tuple(waves)


def _build(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: RecurrentKernelSpec
) -> LeafExecutionProgram:
    gdn = spec.gdn
    if gdn is None:
        raise ValueError("gdn_kernel_requires_gdn_params")
    if min(gdn.hq, gdn.hk, gdn.hv, gdn.dk, gdn.dv) < 1 or any(q < 0 for q in spec.lengths):
        raise ValueError("gdn_kernel_invalid_geometry")
    if op.hccl_group is not None:
        raise ValueError("gdn_collective_requires_separate_kernel")
    if hw.microarch is None:
        raise ValueError("gdn_requires_resolved_microarchitecture")
    stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
    abi = op.abi_binding
    flags = abi.active_feature_flags
    calc = _GdnWork(
        spec,
        gdn,
        _matrix_dtype(spec, gdn, hw),
        frozenset(port.port_name for port in op.input_ports if port.onchip_ub_resident),
    )
    requests = _requests(spec, gdn)
    waves = ()
    workspace = op.workspace_bytes
    pool = "none"
    persistent = 0
    if spec.variant in {"gdn_prefill_chunk64", "gdn_prefill_chunk32"}:
        chunk = 32 if spec.variant == "gdn_prefill_chunk32" else 64
        if (
            gdn.chunk_size != chunk
            or gdn.bt != chunk
            or (chunk == 32 and (hw.soc_arch != "A5" or "gdn_chunk32_prefill" not in flags))
        ):
            raise ValueError("gdn_prefill_chunk_binding_mismatch")
        stages, waves = _prefill(calc, requests, chunk, hw, stream)
    elif spec.variant in {"gdn_decode", "recover_ssm_verify"}:
        recover = spec.recover_ssm if spec.variant == "recover_ssm_verify" else None
        wy = "wy_cube_speculative_verify" in flags
        if spec.variant == "recover_ssm_verify":
            step: SpeculativeStepContract | None = spec.speculative
            if (
                recover is None
                or step is None
                or not step.recover_ssm_enabled
                or step.step_role != "target_verify"
                or step.num_speculative_tokens == 0
            ):
                raise ValueError("gdn_verify_requires_recover_ssm_contract")
            if (recover.align_mode == "mrv2_aligned") != step.mrv2_aligned_ssm_copy:
                raise ValueError("gdn_verify_state_alignment_mismatch")
            if len(requests) > recover.max_num_seqs or any(
                q > step.verify_width for q, _, _ in requests
            ):
                raise ValueError("gdn_verify_capacity_exceeded")
            persistent = calc.record_bytes(recover) * recover.max_num_seqs * step.verify_width
            pool = "ssm_state"
        elif wy:
            raise ValueError("gdn_wy_requires_recover_ssm_verify")
        stages = calc.decode(requests, recover, wy=wy, hw=hw) if requests else ()
    else:
        raise ValueError(f"gdn_kernel_variant_unsupported:{spec.variant}")
    stages = tuple(replace(stage, stream_id=stream.stream_id) for stage in stages)
    runs = ((stage, count) for wave in waves for stage, count in wave.stage_runs())
    total = _total((*((stage, 1) for stage in stages), *runs))
    cube_us = sum(
        flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in total.aic_flops
    )
    compute_us = max(cube_us, total.vector_time_us(dict(hw.vector_peaks_tflops)))
    r = total.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000)
    w = total.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000)
    alpha = hw.microarch.hbm_rw_alpha
    hbm_us = max(r + alpha * w, w + alpha * r)
    capture = op.capture_eligibility or CaptureEligibility(True, op.capture_mode, "device_kernel")
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key,
        op.source_logical_ids,
        op.family,
        abi.implementation_id,
        abi.aclnn_symbol,
        "MIX" if total.total_aic_flops else "AIV",
        capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0, l_star_us=max(compute_us, hbm_us)),
        hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key,
        op.family,
        abi.implementation_id,
        "periodic_waves" if waves else "dag",
        total,
        lineage,
        stream,
        op.output_ports,
        stages,
        _chain(stages),
        tile_waves=waves,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=workspace,
            l2_miss_bytes=int(total.hbm_read_bytes + total.hbm_write_bytes),
            hbm_read_bytes=int(total.hbm_read_bytes),
            hbm_write_bytes=int(total.hbm_write_bytes),
            persistent_delta_bytes=persistent,
            persistent_pool=pool,
        ),
        use_c11_wave_accel=bool(waves),
    )


@dataclass(frozen=True, slots=True)
class LinearAttentionLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        if op.spec.kind != "recurrent":
            raise ValueError("gdn_kernel_requires_recurrent_spec")
        return _build(op, hw, cast(RecurrentKernelSpec, op.spec))


LINEAR_ATTENTION_DESCRIPTOR = LeafKernelDescriptor(
    family_name="linear_attention",
    supported_spec_kinds=frozenset({"recurrent"}),
    owned_implementation_ids=frozenset(
        {
            "gdn_prefill_arch35",
            "gdn_prefill_fla_chunk64_external_qk_kv",
            "vllm_ascend_gdn_decode",
        }
    ),
    kernel=LinearAttentionLeaf(),
    declared_feature_flags=frozenset(
        {
            "gdn_chunk32_prefill",
            "gdn_chunk64_prefill",
            "gdn_projection_multistream_overlap",
            "recurrent_decode_native_kernels",
            "fused_recover_ssm",
            "wy_cube_speculative_verify",
            "gdn_internal_prefill_checkpoints",
        }
    ),
    supports_periodic_waves=True,
    upstream_sources=(
        "vllm_ascend/ops/gdn_checkpoint.py",
        "vllm_ascend/models/qwen_gdn_recoverssm.py",
    ),
)
