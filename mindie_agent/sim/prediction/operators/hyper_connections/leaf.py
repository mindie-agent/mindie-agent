# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed execution programs for rank-local hyper-connections."""

from dataclasses import dataclass, field, replace
from typing import Literal, cast

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeName,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

_NO_WORK = ResourceWorkTerms()
_ATTN_RES_FUSION = "attn_res_prefix_fusion"
_TILEKERNELS_PRE = "tilekernels.mhc_pre_big_fuse_fwd"


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True, slots=True)
class _Storage:
    bits: int
    scale_group: int = 0

    def tensor(self, rows: int, width: int) -> int:
        scale = _ceil_div(width, self.scale_group) if self.scale_group else 0
        return rows * (_ceil_div(width * self.bits, 8) + scale)


def _precision(dtype: str, hw: ResolvedHardwareEnv) -> tuple[_Storage, ComputePrecision]:
    match dtype:
        case "bf16" | "bfloat16":
            return _Storage(16), "bf16"
        case "fp16" | "float16":
            return _Storage(16), "fp16"
        case "fp32" | "float32":
            return _Storage(32), "fp32"
        case "w8a8" | "int8":
            return _Storage(8), "int8"
        case "fp8" | "fp8_e4m3" | "fp8_e5m2":
            precision = "fp8_e5m2" if dtype == "fp8_e5m2" else "fp8_e4m3"
            return _Storage(8), precision if hw.soc_arch == "A5" else "bf16"
        case "mxfp4" | "mx_fp4" | "mxfp4_e2m1":
            return _Storage(4, 32), "mxfp4" if hw.soc_arch == "A5" else "bf16"
        case "mxfp8" | "mx_fp8" | "mxfp8_e4m3":
            return _Storage(8, 32), "mxfp8" if hw.soc_arch == "A5" else "bf16"
        case _:
            raise ValueError(f"hyper_connections_unsupported_dtype:{dtype}")


@dataclass(slots=True)
class _Schedule:
    arch: DieMicroarchSpec
    die: int
    stream_id: int
    stages: list[LeafStageSpec] = field(default_factory=list)
    edges: list[SyncEdge] = field(default_factory=list)
    workspace: int = 0
    ub: int = 0

    def stage(self, name: str, *, work: ResourceWorkTerms = _NO_WORK,
              accesses: tuple[DirectionalHbmAccess, ...] = (), latency_ms: float = 0.0) -> None:
        if self.stages:
            self.edges.append(SyncEdge(self.stages[-1].stage_id, name))
        self.stages.append(LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream_id,
                                         hbm_accesses=accesses))

    def move(self, name: str, *sizes: int, pipe: PipeName = "mte2_aiv",
             direction: Literal["read", "write"] = "read", resident: bool = False) -> None:
        resident = resident and "l2" in dict(self.arch.pipe_rates_per_s)
        sector = self.arch.l2_sector_bytes
        burst = self.arch.hbm_burst_granule_bytes
        accesses = []
        for size in sizes:
            if size:
                aligned = _ceil_div(size, sector) * sector
                hit = aligned if resident else 0
                misses = aligned - hit
                accesses.append(DirectionalHbmAccess(
                    self.die, direction, size, aligned, hit, misses, sector,
                    _ceil_div(misses, burst) * burst, pipe,
                ))
        if accesses:
            self.stage(name, accesses=tuple(accesses))

    def vector(self, name: str, ops: int) -> None:
        if ops:
            self.stage(name, work=ResourceWorkTerms(aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),)))

    def matrix(self, name: str, rows: int, k: int, n: int, storage: _Storage, precision: ComputePrecision,
               *, weight_storage: _Storage | None = None, splits: int = 1, extra_column: bool = False,
               operand_loaded: bool = False) -> None:
        operand = storage.tensor(rows, k)
        weights = (weight_storage or storage).tensor(n, k)
        self.move(f"{name}_inputs", 0 if operand_loaded else operand, weights, pipe="mte2_aic")
        if storage.bits < 16 and precision == "bf16":
            self.vector(f"{name}_dequant", (rows + n) * k)
            operand, weights = 2 * rows * k, 2 * n * k
        self.stage(name, work=ResourceWorkTerms(
            aic_flops=((precision, 2 * rows * k * n),), mte1_bytes=operand + weights,
        ))
        if extra_column:
            self.vector(f"{name}_sum_squares", rows * (2 * k - splits))

    def materialize(self, name: str, size: int, *, from_cube: bool = False,
                    consumer_pipe: PipeName = "mte2_aiv") -> None:
        self.workspace = max(self.workspace, size)
        self.move(f"{name}_store", size, pipe="fixpipe" if from_cube else "mte3", direction="write")
        resident = _ceil_div(size, self.arch.l2_sector_bytes) * self.arch.l2_sector_bytes <= (
            self.arch.l2_bytes * self.arch.l2_effective_fraction
        )
        self.move(f"{name}_reload", size, pipe=consumer_pipe, resident=resident)


def _mhc(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage,
         precision: ComputePrecision, implementation: str) -> None:
    params = spec.mhc
    if params is None or params.hc_mult < 1 or params.split_k < 1 or params.sinkhorn_iters < 0:
        raise ValueError("hyper_connections_invalid_mhc_params")
    t, h, c, s = spec.tokens, spec.hidden_size, params.hc_mult, params.split_k
    x, y = storage.tensor(t * c, h), storage.tensor(t, h)
    coefficients = 4 * t * c * (c + 1)
    if spec.variant == "mhc_post_mix":
        schedule.move("post_inputs", x, y, coefficients)
        schedule.vector("post_mix", t * c * h * (2 * c + 1))
        if params.has_collapse:
            schedule.vector("collapse_and_norm", t * (h * (2 * c + 3) + 2))
        schedule.move("post_output", y if params.has_collapse else x, pipe="mte3", direction="write")
        return

    mix = params.n_mix or c * (c + 2)
    k = h * c
    if not 1 <= s <= k or mix < c * (c + 2):
        raise ValueError("hyper_connections_invalid_mhc_projection")
    partials = 4 * t * s * (mix + 1)
    precomputed = spec.variant == "mhc_sinkhorn" or implementation == _TILEKERNELS_PRE
    if precomputed:
        schedule.move("precomputed_projection", partials)
    else:
        native_pre = implementation == "hc_pre_sinkhorn"
        schedule.matrix("projection", t, k, mix, storage, "hf32" if native_pre else precision,
                        weight_storage=_Storage(32) if native_pre else None, splits=s, extra_column=True)
        if spec.fused_ub_resident and schedule.arch.has_l0c_to_ub and s == 1:
            if 4 * (mix + 1) <= schedule.arch.ub_bytes:
                schedule.ub = 4 * (mix + 1)
                schedule.stage("projection_to_ub", work=ResourceWorkTerms(fixpipe_bytes=partials))
            else:
                schedule.materialize("projection_partials", partials, from_cube=True)
        else:
            schedule.materialize("projection_partials", partials, from_cube=True)
    schedule.move("coefficient_inputs", (mix + 3) * 4)
    half_steps = 2 * params.sinkhorn_iters
    entries, adds = c * c, c * (c - 1)
    sinkhorn = adds + 3 * entries + half_steps * (adds + entries) + max(0, half_steps - 1) * c
    schedule.vector("merge_and_normalize", t * ((mix + 1) * (s - 1) + 3 + 3 * mix + 16 * c + sinkhorn))
    schedule.move("residual_inputs", x)
    schedule.vector("pre_mix", t * h * (2 * c - 1))
    schedule.move("pre_outputs", y, coefficients, pipe="mte3", direction="write")


def _attn_res(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage, fused: bool) -> None:
    params = spec.attn_res
    if params is None or not 0 <= params.valid_history <= params.capacity or params.need_backward:
        raise ValueError("hyper_connections_invalid_attn_res_forward")
    t, h, history = spec.tokens, spec.hidden_size, params.valid_history
    payload = storage.tensor(t, h)
    row = storage.tensor(1, h)
    schedule.move("prefix_inputs", payload, *((payload,) if params.fuse_add else ()))
    if params.fuse_add:
        schedule.vector("prefix_add", 4 * t * h)
        if not fused:
            schedule.materialize("prefix_sum", payload)
    if history:
        # A padded history plane uses independent token rows. A dense plane is contiguous.
        size = row if params.token_stride > t else payload
        history_planes = history * (t if params.token_stride > t else 1)
        # Aggregate equal-size DMA transactions without expanding token/history pairs.
        sector, burst = schedule.arch.l2_sector_bytes, schedule.arch.hbm_burst_granule_bytes
        aligned = _ceil_div(size, sector) * sector * history_planes
        service = _ceil_div(_ceil_div(size, sector) * sector, burst) * burst * history_planes
        schedule.stage("history_inputs", accesses=(DirectionalHbmAccess(
            schedule.die, "read", t * history * row, aligned, 0, aligned, sector, service, "mte2_aiv",
        ),))
        schedule.move("score_weights", row, row)
        rows = history + 1
        score = t * rows * (8 * h + 1) + 3 * h
        mix = t * (5 * rows - 1 + 2 * rows * h)
        schedule.vector("history_scores", score)
        if not fused:
            schedule.materialize("history_scores", 4 * t * rows)
        if fused:
            ub = params.ub_overhead_bytes + (1 + params.cached_rows) * row + 4 * (h + rows)
            if ub > schedule.arch.ub_bytes:
                raise ValueError("hyper_connections_attn_res_ub_exceeded")
            schedule.ub = ub
            reload_rows = max(0, rows - 1 - params.cached_rows)
            if reload_rows:
                # The second history pass reuses rows already staged in this invocation.
                schedule.move("history_reloads", reload_rows * payload, resident=(
                    history * payload + 2 * row <= schedule.arch.l2_bytes * schedule.arch.l2_effective_fraction
                ))
        schedule.vector("history_mix", mix + t * h)
    else:
        schedule.vector("prefix_bypass", 2 * t * h)
    if params.output_norm:
        if not fused:
            schedule.materialize("mixed_prefix", payload)
        schedule.move("output_norm_weights", row)
        schedule.vector("output_norm", t * (7 * h + 3))
    schedule.move("prefix_output", payload, pipe="mte3", direction="write")


def _text_gate(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage,
               precision: ComputePrecision) -> None:
    params = spec.text_gated
    if params is None or min(params.hc_mult, params.d_dim, params.rank) < 1:
        raise ValueError("hyper_connections_invalid_text_gate_params")
    t, h, c, d, r = spec.tokens, spec.hidden_size, params.hc_mult, params.d_dim, params.rank
    raw = r + c * int(params.has_gate)
    x = storage.tensor(t, d)
    schedule.move("text_input", x, 4 * d * int(params.has_gamma))
    groups = c if d == c * h else 1
    schedule.vector("input_rms", t * (3 * d + 2 * groups + d * int(params.has_gamma)))
    schedule.materialize("normalized_input", x, consumer_pipe="mte2_aic")
    schedule.matrix("down_projection", t, d, raw, storage, precision, operand_loaded=True)
    schedule.materialize("down_output", storage.tensor(t, raw), from_cube=True)
    schedule.vector("down_activation", t * (5 * r + 6 * c * int(params.has_gate)))
    schedule.materialize("activated_lowrank", storage.tensor(t, r), consumer_pipe="mte2_aic")
    schedule.matrix("up_projection", t, r, d, storage, precision, operand_loaded=True)
    schedule.materialize("up_output", x, from_cube=True)
    schedule.move("gated_residual_input", x)
    schedule.vector("gated_reduction", 6 * t * c * h)
    schedule.move("text_output", storage.tensor(t, h), storage.tensor(t, c) * int(params.has_gate),
                  pipe="mte3", direction="write")


def _engram(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage) -> None:
    params = spec.engram_gate
    if params is None or not 0 <= params.active_tokens <= spec.tokens or params.branches < 1:
        raise ValueError("hyper_connections_invalid_engram_params")
    rows, h = spec.tokens * params.branches, spec.hidden_size
    chunk = min(params.chunk_dim or h, h, (schedule.arch.ub_bytes - 12) // 12)
    if chunk < 1:
        raise ValueError("hyper_connections_engram_ub_exceeded")
    schedule.ub = chunk * 12 + 12
    size = storage.tensor(rows, h)
    schedule.move("engram_gate_inputs", size, size, storage.tensor(1, h), storage.tensor(1, h), rows)
    schedule.vector("engram_reduce_and_gate", rows * (3 * (h - 1) + 5 * h + 21))
    schedule.move("engram_values", size, size * int(chunk < h))
    schedule.vector("engram_add", 2 * rows * h)
    schedule.move("engram_output", size, pipe="mte3", direction="write")


@dataclass(frozen=True, slots=True)
class HyperConnectionsLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        if op.spec.kind != "hyper_conn" or hw.microarch is None:
            raise ValueError("hyper_connections_requires_spec_and_microarchitecture")
        spec = cast(HyperConnKernelSpec, op.spec)
        if spec.tokens < 0 or (spec.tokens and spec.hidden_size < 1):
            raise ValueError("hyper_connections_invalid_shape")
        arch = hw.microarch
        abi = op.abi_binding
        schedule = _Schedule(arch, op.occurrence_key[2], op.stream_id)
        if spec.tokens:
            storage, precision = _precision(spec.dtype, hw)
            match spec.variant:
                case "attn_res_prefix":
                    _attn_res(schedule, spec, storage, _ATTN_RES_FUSION in abi.active_feature_flags)
                case "text_gated_residual":
                    _text_gate(schedule, spec, storage, precision)
                case "engram_gate":
                    _engram(schedule, spec, storage)
                case _:
                    _mhc(schedule, spec, storage, precision, abi.implementation_id)
        return _program(op, hw, schedule)


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, schedule: _Schedule) -> LeafExecutionProgram:
    abi, arch = op.abi_binding, schedule.arch
    if schedule.stages and any(stage.work.aic_flops for stage in schedule.stages):
        # The AIC signals Fixpipe at the producer boundary.
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_m_fix_ns")
        if flag_ns is not None:
            schedule.stages = [replace(stage, latency_ms=flag_ns / 1e6)
                               if stage.work.fixpipe_bytes or any(a.copy_pipe == "fixpipe" for a in stage.hbm_accesses)
                               else stage for stage in schedule.stages]
    accesses = tuple(access for stage in schedule.stages for access in stage.hbm_accesses)
    matrix = tuple(term for stage in schedule.stages for term in stage.work.aic_flops)
    vector = sum(stage.work.total_aiv_ops for stage in schedule.stages)
    read = sum(int(a.dram_service_bytes) for a in accesses if a.direction == "read")
    write = sum(int(a.dram_service_bytes) for a in accesses if a.direction == "write")
    hits = sum(a.hit_bytes for a in accesses)
    misses = sum(a.miss_bytes for a in accesses)
    fixpipe = sum(a.aligned_bytes for a in accesses if a.copy_pipe == "fixpipe") + sum(
        stage.work.fixpipe_bytes for stage in schedule.stages
    )
    work = ResourceWorkTerms(
        aic_flops=matrix, aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=hits, fixpipe_bytes=fixpipe,
        mte1_bytes=sum(stage.work.mte1_bytes for stage in schedule.stages),
        mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"),
    )
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
    cube = sum(n / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, n in matrix)
    compute = max(cube, work.vector_time_us(dict(hw.vector_peaks_tflops)))
    if fixpipe:
        compute = max(compute, fixpipe * 1e6 / dict(arch.pipe_rates_per_s)["fixpipe"])
    capture = op.capture_eligibility or CaptureEligibility(
        True, op.capture_mode, "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
    )
    if not schedule.stages:
        capture = CaptureEligibility(False, op.capture_mode, "device_kernel")
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if matrix else "AIV", capture, TheoreticalLowerBound(compute, hbm, 0, l_star_us=max(compute, hbm)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
        op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"), emitted_ports=op.output_ports,
        stages=tuple(schedule.stages), sync_edges=tuple(schedule.edges),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=schedule.workspace, ub_peak_bytes=schedule.ub,
            l2_hit_bytes=hits, l2_miss_bytes=misses, hbm_read_bytes=read, hbm_write_bytes=write,
        ),
    )


HYPER_CONNECTIONS_DESCRIPTOR = LeafKernelDescriptor(
    "hyper_connections", frozenset({"hyper_conn"}),
    frozenset({
        "hyper_connections_composite", "mhc_composite", "mhc_pre_mix_composite", "mhc_post_mix_composite",
        "mhc_sinkhorn_composite", "text_gated_residual_composite", "attn_res_prefix_composite",
        "attention_residual_composite", "engram_gate_composite", "hc_pre_sinkhorn", "hc_post",
        "AttnResFwd", "attn_res_fwd", "aclnnTextGatedResidual", "vllm_ascend_attn_res_prefix", _TILEKERNELS_PRE,
    }),
    HyperConnectionsLeaf(), frozenset({_ATTN_RES_FUSION}),
    upstream_sources=("vllm-ascend/csrc/moe/hc_pre", "vllm-ascend/csrc/attention/attn_res_fwd",
                      "ops-transformer/mhc/text_gated_residual"),
)
