# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property guards for physical rooflines, work scaling and unseen models."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, replace
from functools import cache
from json import dumps as json_dumps
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Literal, TypeVar

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import audit_post_lowering_capture, compile_logical_step
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import kernel_receipt
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CoreType,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    GdnParams,
    GroupedMatrixParams,
    KdaParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    MlaParams,
    MoeDispatchKernelSpec,
    PagedAttentionParams,
    RecurrentKernelSpec,
    RotaryParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import logical_boundary_sha256
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    executable_port_bindings,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from tests.property._pbt import for_all

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_Arch = Literal["A2", "A3", "A5"]
_Dtype = Literal["bf16", "fp16"]
_CubeDtype = Literal["bf16", "fp16", "fp8_e4m3", "fp32"]
_ARCHES: tuple[_Arch, ...] = ("A2", "A3", "A5")
_DTYPES: tuple[_Dtype, ...] = ("bf16", "fp16")
_SKUS = {"A2": "Ascend910B4", "A3": "Ascend910_9362", "A5": "Ascend950DT_9582"}
_EPS_US = 1e-9
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _Shape:
    arch: _Arch
    dtype: _Dtype
    batch: int
    seq_len: int
    width: int
    heads: int = 1


def _shrink_fields(sample: _T, minimum: _T) -> Iterator[_T]:
    """Shrink one field at a time while keeping shape and arithmetic constraints."""
    for field in fields(sample):
        current = getattr(sample, field.name)
        smaller = getattr(minimum, field.name)
        if current != smaller:
            yield replace(sample, **{field.name: smaller})


def _run(
    request: pytest.FixtureRequest,
    gen: Callable[[Random], _T],
    check: Callable[[_T], None],
    shrink: Callable[[_T], Iterator[_T]],
    *,
    examples: int = 12,
) -> None:
    # Include the parameter ID in the seed and in the runnable -k selector.
    for_all(gen, check, examples=examples, name=request.node.name, shrink=shrink)


def _assert_bound(duration_us: float, l_star_us: float) -> None:
    assert isfinite(duration_us) and duration_us >= 0.0, f"invalid prediction {duration_us} us"
    assert isfinite(l_star_us) and l_star_us >= 0.0, f"invalid physical L* {l_star_us} us"
    assert duration_us + _EPS_US >= l_star_us, f"prediction {duration_us} us < L* {l_star_us} us"


def _kernel(
    family: str,
    spec: LeafKernelSpec,
    implementation: str,
    symbol: str,
    *,
    launch_path: Literal["aclnn", "fla_npu", "hccl"] = "aclnn",
    group: HcclCommGroup | None = None,
) -> PhysicalKernelOp:
    return PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "probe"),
        source_logical_ids=(),
        family=family,
        abi_binding=ResolvedAbiCapability(implementation, symbol, True, Slot(), launch_path, "caller", Slot()),
        inputs=(),
        outputs=(),
        spec=spec,
        workspace_bytes=0,
        hccl_group=Slot.of(group) if group is not None else Slot.empty(),
        stream_id=0,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )


def _resolve_inline_scenario(
    config: dict[str, str | int | bool | list[str]],
    sku: str,
    *,
    num_devices: int = 1,
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    sp: bool = False,
    raw_eager: bool = False,
    moe_comm_mode: Literal["alltoall"] | None = None,
    fused_mc2: int | None = None,
    graph_capture: Literal["eager", "piecewise", "full"] | None = None,
) -> ResolvedScenario:
    with TemporaryDirectory(prefix="mindie-pbt-lstar-") as stage:
        cfg_path = Path(stage) / "config.json"
        cfg_path.write_text(json_dumps(config), encoding="utf-8")
        raw_dtype = str(config.get("torch_dtype", "bfloat16"))
        quant = "fp16" if raw_dtype == "float16" else "bf16"
        spec = SimulationSpec(
            model=str(cfg_path),
            hardware=HardwareTarget(sku=sku, num_devices=num_devices),
            parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=1, sp=True if sp else UNSET),
            env=RuntimeEnv(
                stack="raw_eager" if raw_eager else UNSET,
                cann_version="9.3",
            ),
            opt=OptimizationSpec(
                quant=quant,
                graph_capture=graph_capture if graph_capture is not None else ("eager" if raw_eager else UNSET),
                moe_comm_mode=moe_comm_mode if moe_comm_mode is not None else UNSET,
                fused_mc2=fused_mc2 if fused_mc2 is not None else UNSET,
                feature_track="eager" if raw_eager else UNSET,
            ),
            workload=WorkloadSpec(prompt_tokens=16, output_tokens=2, concurrency=1),
            admission_tier="structural_probe",
        )
        scenario = resolve_scenario(spec, enforce_production_admission=False)
        model_name = str(config.get("name") or "pbt-inline-model")
        return replace(scenario, model_spec=replace(scenario.model_spec, name=model_name))


def _compile_scenario(
    scenario: ResolvedScenario,
    workload_request: DecodeRequest | PrefillRequest,
    *,
    scope: Literal["model", "body"] = "model",
    exclude_optimizations: tuple[str, ...] = (),
) -> tuple[Case, CanonicalOriginSpine, PhysicalKernelPlan]:
    resolved_step = resolve_step(scenario, workload_request)
    compiled = compile_logical_step(resolved_step)
    built_graph = compiled.build_result
    case = built_graph.deployment.as_case()
    feature_options = (
        Slot.of(FeatureRequestOptions(exclude_optimizations=frozenset(exclude_optimizations)))
        if exclude_optimizations
        else EMPTY_SLOT
    )
    spine = CanonicalOriginSpine(
        case,
        primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
        feature_options=feature_options,
        resource_fusion=False,
    )
    if not exclude_optimizations and scope == built_graph.request.scope:
        return case, spine, compiled.physical_plan
    step_req = replace(built_graph.request, scope=scope)
    env = spine.resolve_environment(step_req, scenario=built_graph.deployment.contract)
    raw_plan = spine.compile_logical_program(
        compiled.verified_program,
        environment=env,
        request=step_req,
        request_views=dict(built_graph.request.requests_by_replica),
        resource_fusion=False,
    )
    plan, _ = audit_post_lowering_capture(
        capture_intent=compiled.build_result.capture_intent,
        verified_program=compiled.verified_program,
        physical_plan=raw_plan,
        deployment=built_graph.deployment, request_views=dict(built_graph.request.requests_by_replica),
        env=env,
    )
    return case, spine, plan


@dataclass(frozen=True, slots=True)
class _ModelShape:
    hidden_size: int
    layers: int
    experts: int
    vocab_size: int
    dtype: _Dtype
    heads: int
    kv_heads: int

    def config(self, *, top_k: int = 2) -> dict[str, str | int | bool | list[str]]:
        return {
            "name": "pbt-inline-moe" if self.experts else "pbt-inline-dense",
            "model_type": "qwen3_moe" if self.experts else "qwen3",
            "architectures": ["Qwen3MoeForCausalLM" if self.experts else "Qwen3ForCausalLM"],
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.hidden_size // self.heads,
            "num_experts": self.experts,
            "num_experts_per_tok": top_k if self.experts else 0,
            "moe_intermediate_size": self.hidden_size // 2,
            "intermediate_size": 3 * self.hidden_size,
            "vocab_size": self.vocab_size,
            "torch_dtype": "bfloat16" if self.dtype == "bf16" else "float16",
            "hidden_act": "silu",
            "attention_bias": False,
            "qkv_bias": False,
            "max_position_embeddings": 4096,
        }


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("moe", (False, True), ids=("dense", "moe"))
def test_unseen_model_composes_and_evaluates_with_bound_runtime(
    request, arch: _Arch, dtype: _Dtype, moe: bool,
):
    primitives = load_primitives(_SKUS[arch], require_calibrated=True)

    def generate(rng: Random) -> _ModelShape:
        # Every head count divides every hidden size and every KV-head count
        # divides every query-head count. Shrink preserves both GQA constraints.
        return _ModelShape(rng.choice((512, 768, 1024)), rng.randint(1, 3), rng.choice((8, 16)) if moe else 0,
                           rng.randrange(1024, 4097, 256), dtype, rng.choice((4, 8)),
                           rng.choice((1, 2, 4)))

    def check(shape: _ModelShape) -> None:
        scenario = _resolve_inline_scenario(shape.config(), _SKUS[arch])
        case, spine, plan = _compile_scenario(
            scenario,
            DecodeRequest(bs=2, ctx=16),
            scope="model",
        )
        assert plan.hardware_env.soc_arch == arch
        assert (case.model.hidden_size, case.model.layers, case.model.num_experts, case.model.vocab_size,
                case.model.activation_dtype, case.model.num_heads, case.model.num_kv_heads) == (
                    shape.hidden_size, shape.layers, shape.experts, shape.vocab_size,
                    shape.dtype, shape.heads, shape.kv_heads,
                )
        ops = tuple(op for _, entries in plan.kernels_by_rank for op in entries)
        assert ops
        for op in ops:
            op.validate_executable_abi()
        receipt = spine.evaluate(plan, "model")
        assert receipt.summary.step_span_us > 0
        _assert_bound(receipt.summary.step_span_us, receipt.summary.l_star_step_us)
        assert {row.occurrence_key for row in receipt.kernels} == {op.occurrence_key for op in ops}
        for row in receipt.kernels:
            assert isfinite(row.start_us) and row.start_us >= 0, row.occurrence_key
            _assert_bound(row.duration_us, row.l_star_us)
            assert row.capture_lineage.present, row.occurrence_key
            if row.compute_ops or row.vector_ops or row.hbm_total_bytes or row.link_bytes:
                assert row.duration_us > 0, row.occurrence_key
        binding = receipt.hardware_env.primitive_binding
        assert binding.mode == "bundled"
        calibration = receipt.hardware_env.calibration_receipt
        assert calibration.present
        assert primitives.source.present and binding.manifest_sha256 == primitives.source.value.manifest_sha256
        warnings = (*calibration.value.warnings, *primitives.warnings)
        assert all("uncalibrated" not in warning.lower() for warning in warnings), warnings

    minimum = _ModelShape(512, 1, 8 if moe else 0, 1024, dtype, 4, 1)

    def shrink(sample: _ModelShape) -> Iterator[_ModelShape]:
        if sample != minimum:
            yield minimum
        yield from _shrink_fields(sample, minimum)

    _run(request, generate, check, shrink, examples=6)


@dataclass(frozen=True, slots=True)
class _Replay:
    spine: CanonicalOriginSpine
    plan: PhysicalKernelPlan

    def run(self, op: PhysicalKernelOp) -> EvaluatedOriginReceipt:
        replica, _, rank, op_id = op.occurrence_key
        roots = ((replica, op_id),)
        kernels = ((rank, (op,)),)
        envelope = self.plan.execution_envelope.value
        graph_sha = logical_boundary_sha256(envelope.logical_graph_payload_sha256, roots)
        envelope = replace(
            envelope, logical_roots=roots, subgraph_demand_sha256="", pre_contraction_demand_sha256="",
            runner_schedule=replace(envelope.runner_schedule, runner_io=False, transfers_by_replica=()),
        ).with_port_bindings(graph_sha, executable_port_bindings(kernels))
        context = replace(self.plan.replay_context.value, logical_op_ids=roots, runner_io=False)
        standalone = replace(
            self.plan,
            logical_graph_sha256=graph_sha,
            kernels_by_rank=kernels,
            subgraph_demand=EMPTY_SLOT,
            pre_contraction_demand=EMPTY_SLOT,
            semantic_regions=(),
            persistent_buffers=(),
            capture_segments=(),
            capture_declarations=(),
            directed_wire_cuts_us=(),
            replay_context=Slot.of(context),
            execution_envelope=Slot.of(envelope),
        )
        return self.spine.evaluate(standalone, envelope.replay_scope.step_scope)

    def measure(self, op: PhysicalKernelOp) -> EvaluatedKernelReceipt:
        result = self.run(op)
        (receipt,) = result.kernels
        assert receipt.traffic_basis == "executed_leaf", receipt.occurrence_key
        _assert_bound(receipt.duration_us, receipt.l_star_us)
        _assert_bound(result.summary.step_span_us, result.summary.l_star_step_us)
        return receipt


@cache
def _prepare_replay(arch: _Arch) -> _Replay:
    # The compiled baseline depends only on inline geometry and bundled
    # simulator assets. Each evaluation replaces its kernel plan immutably.
    shape = _ModelShape(512, 1, 0, 1024, "bf16", 8, 2)
    scenario = _resolve_inline_scenario(shape.config(), _SKUS[arch], num_devices=2, tp=2, raw_eager=True)
    _, spine, plan = _compile_scenario(scenario, DecodeRequest(bs=1, ctx=16), scope="model")
    return _Replay(spine, plan)


_ReplayFor = Callable[[_Arch], _Replay]


@pytest.fixture
def replay(isolate_host_environment: Path) -> _ReplayFor:
    # The shared fixture redirects the host config, data, auth, cache and temp paths.
    return _prepare_replay


def _matrix(
    m: int, n: int, k: int, dtype: _CubeDtype, *, tiles: tuple[int, int, int] = (16, 32, 64),
) -> PhysicalKernelOp:
    dtype_code = parse_dtype_code(dtype)
    spec = MatrixKernelSpec(
        m=m, n=n, k=k, dtype_a=dtype_code, dtype_b=dtype_code, compute_dtype=dtype_code,
        output_dtype=DTypeCode.BF16 if dtype_code == DTypeCode.FP8_E4M3 else dtype_code,
        layout_b="ND", tile_m=tiles[0], tile_n=tiles[1], tile_k=tiles[2],
    )
    return _kernel("matrix", spec, "aclnnMatmul", "aclnnMatmul")


def _attention(family: str, shape: _Shape) -> PhysicalKernelOp:
    mla = family != "attention"
    if family == "attention":
        variant, impl = "gqa_decode", "fused_infer_attention_score"
    elif family == "mla":
        variant, impl = "mla_decode", "mla_decode"
    else:
        variant, impl = "paged_mla", "paged_mla_attention"
    dtype_code = parse_dtype_code(shape.dtype)
    spec = AttentionKernelSpec(
        variant=variant, batch_size=shape.batch, query_tokens=shape.batch,
        sequences=((1, shape.seq_len),) * shape.batch, num_q_heads=shape.heads,
        head_dim=576 if mla else shape.width, v_head_dim=512 if mla else shape.width,
        query_dtype=dtype_code, kv_dtype=dtype_code, output_dtype=dtype_code,
        mla=Slot.of(bound_mla) if (bound_mla := MlaParams(512, v_head_dim=512) if mla else None) is not None else Slot(),
        paged=Slot.of(bound_paged) if (bound_paged := PagedAttentionParams(page_size=128) if family == "paged_mla" else None) is not None else Slot(),
    )
    return _kernel(family, spec, impl, "aclnnFusedInferAttentionScore")


def _tiny_kernel(family: str, sample: _Shape) -> PhysicalKernelOp:
    if family == "matrix":
        return _matrix(sample.batch, sample.width, sample.width, sample.dtype)
    if family == "vector":
        dtype_code = parse_dtype_code(sample.dtype)
        spec = VectorNormKernelSpec(
            rows=sample.batch, width=sample.width, input_dtype=dtype_code, output_dtype=dtype_code,
        )
        return _kernel("vector", spec, "torch_npu.npu_rms_norm", "aclnnRmsNorm")
    return _attention(family, sample)


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("family", ("matrix", "attention", "vector", "paged_mla"))
def test_tiny_lstar_has_no_software_floor(request, replay: _ReplayFor, arch: _Arch, family: str):
    minimum = _Shape(arch, "bf16", 1, 1, 16)

    def generate(rng: Random) -> _Shape:
        return _Shape(arch, rng.choice(_DTYPES), rng.randint(1, 2) if family in {"matrix", "vector"} else 1,
                      rng.randint(1, 4) if family in {"attention", "paged_mla"} else 1,
                      rng.choice((16, 32)) if family != "paged_mla" else 16)

    def check(sample: _Shape) -> None:
        op = _tiny_kernel(family, sample)
        pipeline = replay(arch)
        result = pipeline.run(op)
        (row,) = result.kernels
        _assert_bound(row.duration_us, row.l_star_us)
        _assert_bound(result.summary.step_span_us, result.summary.l_star_step_us)
        assert row.traffic_basis == "executed_leaf"
        if family == "paged_mla":
            assert row.duration_us < 20.0, f"tiny paged MLA prediction retained a 20-us floor: {row.duration_us} us"
        kernel_floor, step_floor = row.l_star_us, result.summary.l_star_step_us
        assert max(kernel_floor, step_floor) < 0.5, (
            f"tiny {family} reported kernel/step L* {kernel_floor:.9g}/{step_floor:.9g} us "
            f"for {row.compute_ops:g} FLOPs and {row.hbm_total_bytes} DRAM bytes "
            f"(prediction {row.duration_us:.9g} us)"
        )
        program = pipeline.spine.lower_kernel(op, pipeline.plan.hardware_env).source
        bound = program.lineage.theoretical_bound
        assert bound.l_star_us < 0.5, f"tiny {family} leaf L* {bound.l_star_us:.9g} us"
        # The same admitted work under two software envelopes must have the same L*.
        # kernel_receipt gets a replay window long enough for both envelopes.
        changed = replace(program, floor=replace(program.floor, minimum_ms=0.02))
        nominal = kernel_receipt(op, pipeline.plan.hardware_env, 0.0, 100.0, Slot.of(program))
        delayed = kernel_receipt(op, pipeline.plan.hardware_env, 0.0, 100.0, Slot.of(changed))
        assert delayed.l_star_us == pytest.approx(nominal.l_star_us, abs=_EPS_US, rel=0), (
            f"changing only the software envelope changed L* {nominal.l_star_us} -> {delayed.l_star_us} us"
        )

    _run(request, generate, check, lambda sample: _shrink_fields(sample, minimum))


@dataclass(frozen=True, slots=True)
class _CubeShape:
    dtype: _CubeDtype
    m: int
    n: int
    k: int


def _generate_cube(rng: Random) -> _CubeShape:
    return _CubeShape(rng.choice(_DTYPES), rng.choice((2048, 2560, 3072)),
                      rng.choice((2048, 3072, 4096)), rng.choice((4096, 5120, 6144)))


def _shrink_cube(sample: _CubeShape) -> Iterator[_CubeShape]:
    yield from _shrink_fields(sample, _CubeShape("bf16", 2048, 2048, 4096))


def _work_leaf(
    op: PhysicalKernelOp, core_type: CoreType, stage_id: str, work: ResourceWorkTerms,
) -> LeafExecutionProgram:
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, op.abi_binding.implementation_id,
        op.abi_binding.aclnn_symbol, core_type, CaptureEligibility(True, "eager", "device_kernel"),
        TheoreticalLowerBound(0.0, 0.0, 0.0),
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, op.abi_binding.implementation_id, "dag", work, lineage,
        StreamOverlapContract(0, "compute"), stages=(LeafStageSpec(stage_id, work),),
    )


def _cube_cut(hw: ResolvedHardwareEnv, sample: _CubeShape) -> EvaluatedKernelReceipt:
    m, n, k = sample.m, sample.n, sample.k
    input_bytes = {"bf16": 2, "fp16": 2, "fp8_e4m3": 1, "fp32": 4}[sample.dtype]
    output_bytes = 2 if sample.dtype == "fp8_e4m3" else input_bytes
    # Declared ideal GEMM reads A and B and writes C exactly once. At these
    # intensities the physical Cube resource dominates the ideal HBM cut.
    op = _matrix(m, n, k, sample.dtype)
    work = ResourceWorkTerms(
        aic_flops=((sample.dtype, 2 * m * n * k),),
        hbm_read_bytes=input_bytes * (m * k + k * n), hbm_write_bytes=output_bytes * m * n,
    )
    leaf = _work_leaf(op, "AIC", "cube", work)
    service_us = 2 * m * n * k / (hw.native_cube_peak_tflops(sample.dtype) * 1e6)
    row = kernel_receipt(op, hw, 0.0, 2 * service_us, Slot.of(leaf))
    _assert_bound(row.duration_us, row.l_star_us)
    assert row.bound_type == "aic", f"probe must remain Cube bound: {row.bound_type}"
    return row


def test_compute_lstar_matches_inverse_cube_peak_across_arches(request):
    environments = tuple(resolve_hardware_env(sku, mode="disabled") for sku in (
        _SKUS["A2"], _SKUS["A3"], "Ascend910_9382", _SKUS["A5"],
    ))

    def check(sample: _CubeShape) -> None:
        peaks = tuple(dict(hw.cube_peaks_tflops)[sample.dtype] for hw in environments)
        assert 0 < min(peaks[:-1]) <= max(peaks[:-1]) < peaks[-1], (
            f"A2/A3/A5 {sample.dtype} peaks {peaks} TFLOPS"
        )
        floors = tuple(_cube_cut(hw, sample).l_star_us for hw in environments)
        flops = 2 * sample.m * sample.n * sample.k
        assert floors == pytest.approx(tuple(flops / (peak * 1e6) for peak in peaks), rel=1e-12)
        assert floors[-1] < min(floors[:-1])

    _run(request, _generate_cube, check, _shrink_cube, examples=20)


# Standalone arch3510 Cube rates at 1.65 GHz. BF16/FP16 and FP8 issue
# 8192 and 16384 FLOPs/cycle/AIC. FP32 uses 16 x 16 x K=1 at 2 FLOPs/MAC.
_950_CUBE_BINS = (
    ("Ascend950DT_425_96", 28, 378.4704, 756.9408, 23.6544),
    ("Ascend950DT_486_96", 32, 432.5376, 865.0752, 27.0336),
    ("Ascend950DT_547_96", 36, 486.6048, 973.2096, 30.4128),
)


@pytest.mark.parametrize("sku,cores,half_peak,fp8_peak,fp32_peak", _950_CUBE_BINS, ids=("28aic", "32aic", "36aic"))
def test_a5_lstar_uses_rated_cube_throughput(
    request, replay: _ReplayFor, sku: str, cores: int, half_peak: float, fp8_peak: float, fp32_peak: float,
):
    hw = resolve_hardware_env(sku, mode="disabled")
    assert hw.microarch.present and hw.microarch.value.aic_count == cores
    rated_peaks: tuple[tuple[_CubeDtype, float], ...] = (
        ("bf16", half_peak), ("fp16", half_peak), ("fp8_e4m3", fp8_peak), ("fp32", fp32_peak),
    )

    def check(sample: _CubeShape) -> None:
        flops = 2 * sample.m * sample.n * sample.k
        for dtype, rating in rated_peaks:
            floor = _cube_cut(hw, replace(sample, dtype=dtype)).l_star_us
            assert flops / floor / 1e6 == pytest.approx(rating, rel=1e-12), (sku, dtype)

    _run(request, _generate_cube, check, _shrink_cube)

    if cores == 32:
        # This high-intensity GEMM exercises the production matrix lowering.
        # Modeled operand reloads affect replay latency and can exceed the physical Cube cut.
        pipeline = replay("A5")
        m, n, k = 2048, 4096, 7168
        flops = 2 * m * n * k
        rows = tuple(pipeline.measure(_matrix(m, n, k, dtype, tiles=(0, 0, 0))) for dtype in ("bf16", "fp8_e4m3"))
        assert tuple(row.useful_flops for row in rows) == (flops, flops)
        peaks = tuple(flops / row.l_star_us / 1e6 for row in rows)
        assert peaks == pytest.approx((half_peak, fp8_peak), rel=1e-12)


@dataclass(frozen=True, slots=True)
class _MemoryShape:
    arch: _Arch
    dtype: _Dtype
    elements: int
    bandwidth_gbps: int
    scale: int


def test_hbm_lstar_matches_bytes_and_inverse_bandwidth(request):
    def generate(rng: Random) -> _MemoryShape:
        return _MemoryShape(rng.choice(_ARCHES), rng.choice(_DTYPES), rng.randint(8, 64) * 1024,
                            rng.choice((800, 1200, 1600)), rng.randint(2, 4))

    def check(sample: _MemoryShape) -> None:
        # Exercise physical peak vs effective HBM cap end to end in derivation.
        # Read-only streamed weights isolate the HBM resource in the ideal cut.
        io = ResourceWorkTerms(hbm_read_bytes=sample.elements * 2)
        spec = VectorNormKernelSpec(rows=1, width=sample.elements, input_dtype=parse_dtype_code(sample.dtype))
        op = _kernel("vector", spec, "torch_npu.npu_rms_norm", "aclnnRmsNorm")
        leaf = _work_leaf(op, "AIV", "read", io)
        floors = []
        for bandwidth in (sample.bandwidth_gbps, sample.bandwidth_gbps * sample.scale):
            hardware = derive_hardware_sku(
                _SKUS[sample.arch], sku=f"pbt-hbm-{bandwidth}", hbm_peak_bytes_per_s=bandwidth * 1e9,
                hbm_efficiency=0.75,
            )
            hw = resolve_hardware_env(hardware, mode="disabled")
            service_us = io.hbm_read_bytes / (bandwidth * 1e3)
            row = kernel_receipt(op, hw, 0.0, 2 * service_us, Slot.of(leaf))
            _assert_bound(row.duration_us, row.l_star_us)
            assert row.bound_type == "hbm"
            assert row.l_star_us == pytest.approx(service_us, rel=1e-12)
            floors.append(row.l_star_us)
        assert floors[0] == pytest.approx(floors[1] * sample.scale, rel=1e-12)

    minimum = _MemoryShape("A2", "bf16", 8192, 800, 2)
    _run(request, generate, check, lambda sample: _shrink_fields(sample, minimum), examples=16)


def _gdn(family: str, sample: _Shape) -> PhysicalKernelOp:
    prefill = family == "linear_attention"
    if not prefill:
        implementation = symbol = "aclnnRecurrentGatedDeltaRule"
    elif sample.arch == "A5":
        implementation, symbol = "gdn_prefill_arch35", "aclnnChunkGatedDeltaRule"
    else:
        implementation, symbol = "gdn_prefill_fla_chunk64_external_qk_kv", "aclnnChunkGatedDeltaRule"
    spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64" if prefill else "gdn_decode", dtype=parse_dtype_code(sample.dtype),
        lengths=(sample.seq_len,) * sample.batch,
        gdn=Slot.of(GdnParams(sample.heads, sample.heads, sample.heads, sample.width, sample.width)),
    )
    return _kernel(family, spec, implementation, symbol)


def _scaling_kernel(family: str, sample: _Shape) -> PhysicalKernelOp:
    batch, width, dtype = sample.batch, sample.width, sample.dtype
    if family == "matrix":
        return _matrix(32 * batch, width, width, dtype)
    if family == "mx_quant_matrix":
        spec = MatrixKernelSpec(
            variant="mxfp4_gemm", m=32 * batch, n=width, k=2 * width,
            dtype_a=DTypeCode.MXFP4, dtype_b=DTypeCode.MXFP4, compute_dtype=DTypeCode.MXFP4,
            output_dtype=parse_dtype_code(dtype),
        )
        return _kernel(family, spec, "deepgemm_mx4", "aclnnQuantMatmulV5")
    if family == "grouped_moe":
        return _grouped((32 * batch,) * sample.heads, width, dtype)
    if family in {"attention", "mla", "paged_mla"}:
        return _attention(family, sample)
    if family == "kda":
        spec = RecurrentKernelSpec(
            variant="kda_chunk_prefill", lengths=(sample.seq_len,) * batch, dtype=parse_dtype_code(dtype),
            kda=Slot.of(KdaParams(sample.heads, sample.heads, width, width, use_gate_in_kernel=False)),
        )
        return _kernel(family, spec, "kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd", launch_path="fla_npu")
    if family in {"linear_attention", "recurrent"}:
        return _gdn(family, sample)
    assert family == "rotary"
    dtype_code = parse_dtype_code(dtype)
    spec = VectorNormKernelSpec(
        variant="rotary_embedding", rows=batch * sample.heads, width=width,
        input_dtype=dtype_code, output_dtype=dtype_code, num_heads=sample.heads, head_dim=width,
        rotary=Slot.of(RotaryParams(width, width, sample.heads, width)),
    )
    return _kernel(family, spec, "rotary_position_embedding", "aclnnRotaryPositionEmbedding")


def _grouped(rows: tuple[int, ...], width: int, dtype: _Dtype) -> PhysicalKernelOp:
    dtype_code = parse_dtype_code(dtype)
    spec = MatrixKernelSpec(
        variant="grouped_gemm", m=sum(rows), n=width, k=width,
        dtype_a=dtype_code, dtype_b=dtype_code, compute_dtype=dtype_code, output_dtype=dtype_code,
        grouped=Slot.of(GroupedMatrixParams(group_rows=rows, allocated_rows=sum(rows), group_list_type="count")),
    )
    return _kernel("grouped_moe", spec, "grouped_gemm", "aclnnGroupedMatmulV4")


def _monotone(
    low: EvaluatedKernelReceipt, high: EvaluatedKernelReceipt, axis: str, *, strict: bool,
) -> None:
    assert high.l_star_us + _EPS_US >= low.l_star_us, (
        f"{axis} increased but L* fell {low.l_star_us:.9g} -> {high.l_star_us:.9g} us"
    )
    if strict:
        assert high.duration_us > low.duration_us, (
            f"{axis} increased but prediction did not rise {low.duration_us:.9g} -> {high.duration_us:.9g} us "
            f"(L* {low.l_star_us:.9g} -> {high.l_star_us:.9g} us)"
        )
    else:
        assert high.duration_us + _EPS_US >= low.duration_us, (
            f"{axis} increased but prediction fell {low.duration_us:.9g} -> {high.duration_us:.9g} us"
        )


@pytest.mark.parametrize(("family", "axis", "strict"), [
    (family, axis, strict)
    for family, axis, check_above_floor in (
        ("matrix", "batch", False),
        ("mx_quant_matrix", "batch", False),
        ("grouped_moe", "batch", False),
        ("attention", "batch", True),
        ("attention", "seq_len", True),
        ("mla", "seq_len", False),
        ("paged_mla", "batch", True),
        ("paged_mla", "seq_len", True),
        ("kda", "batch", True),
        ("kda", "seq_len", True),
        ("linear_attention", "batch", True),
        ("linear_attention", "seq_len", True),
        ("recurrent", "batch", False),
        ("rotary", "batch", False),
    )
    for strict in ((False, True) if check_above_floor else (False,))
])
def test_operator_work_scales(request, replay: _ReplayFor, family: str, axis: str, strict: bool):
    # Decode attention has one KV head in this probe. Its working set needs
    # longer histories to exceed the launch floor even on the fastest die.
    minimum = (
        _Shape("A2", "bf16", 8, 4096, 256, 8) if family in {"attention", "paged_mla"}
        else _Shape("A2", "bf16", 4, 1024, 128, 8)
    ) if strict else _Shape(
        "A2", "bf16", 1, 1, 128 if family in {"matrix", "mx_quant_matrix", "grouped_moe"} else 32,
    )

    def generate(rng: Random) -> _Shape:
        arch = "A5" if family == "mx_quant_matrix" else rng.choice(_ARCHES)
        if strict:
            return _Shape(arch, rng.choice(_DTYPES), rng.randint(minimum.batch, minimum.batch + 2),
                          minimum.seq_len * rng.choice((1, 2)), minimum.width,
                          minimum.heads * rng.choice((1, 2)))
        if family in {"matrix", "mx_quant_matrix", "grouped_moe"}:
            return _Shape(arch, rng.choice(_DTYPES), rng.randint(1, 4), 1,
                          rng.choice((128, 256)), rng.randint(1, 4) if family == "grouped_moe" else 1)
        seq_len = 1 if family in {"recurrent", "rotary"} else rng.choice((1, 2, 8, 32, 65))
        return _Shape(arch, rng.choice(_DTYPES), rng.randint(1, 3), seq_len,
                      rng.choice((32, 64)), rng.choice((1, 2, 4)))

    def check(sample: _Shape) -> None:
        pipeline = replay(sample.arch)
        larger = replace(sample, **{axis: 2 * getattr(sample, axis)})
        low, high = (pipeline.measure(_scaling_kernel(family, shape)) for shape in (sample, larger))
        _monotone(low, high, axis, strict=strict)
        # Tiling may hold an issued counter constant. Useful work or actual
        # traffic must still increase when more logical work is requested.
        assert (high.useful_flops > low.useful_flops or high.hbm_total_bytes > low.hbm_total_bytes
                or high.vector_ops > low.vector_ops), (
            f"{axis} increased without increasing useful arithmetic or DRAM traffic for {family}"
        )

    def shrink(sample: _Shape) -> Iterator[_Shape]:
        # Keep the failing silicon fixed. Its floor and lowering rules differ.
        yield from _shrink_fields(sample, replace(minimum, arch=sample.arch))

    if (family, axis, strict) == ("attention", "batch", False):
        check(_Shape("A2", "bf16", 1, 1, 32, 1))
    _run(request, generate, check, shrink)


@dataclass(frozen=True, slots=True)
class _ExpertLoad:
    arch: _Arch
    dtype: _Dtype
    rows_per_expert: int
    local_experts: int
    shift: int


def test_expert_skew_increases_hot_rank_work(request, replay: _ReplayFor):
    def generate(rng: Random) -> _ExpertLoad:
        return _ExpertLoad(rng.choice(_ARCHES), rng.choice(_DTYPES), rng.choice((32, 48, 64)),
                           rng.choice((2, 4)), rng.choice((16, 24)))

    def check(sample: _ExpertLoad) -> None:
        pipeline = replay(sample.arch)
        base, shift = sample.rows_per_expert, sample.shift
        # Redistribute a fixed global batch between two expert ranks. The
        # hot rank still has the same bank of experts and the same K and N.
        balanced = (base,) * sample.local_experts
        hot, cold = ((base + delta,) * sample.local_experts for delta in (shift, -shift))
        assert sum(hot) + sum(cold) == 2 * sum(balanced)
        low, high = (pipeline.measure(_grouped(rows, 128, sample.dtype)) for rows in (balanced, hot))
        assert high.useful_flops * base == low.useful_flops * (base + shift)
        _monotone(low, high, "expert_skew", strict=False)

    minimum = _ExpertLoad("A2", "bf16", 32, 2, 16)
    _run(request, generate, check, lambda sample: _shrink_fields(sample, minimum))


@dataclass(frozen=True, slots=True)
class _Collective:
    arch: _Arch
    dtype: _Dtype
    payload_bytes: int


def _comm_group(hw: ResolvedHardwareEnv) -> HcclCommGroup:
    assert hw.fabric.present
    fabric = hw.fabric.value
    tier = fabric.resolve_tier_for_group(2, spans_packages=fabric.dies_per_package == 1,
                                         spans_nodes=False, spans_pods=False)
    protocol = tier.protocol.upper()
    transport = "URMA" if "URMA" in protocol else "RoCE" if "ROCE" in protocol else "HCCS"
    return HcclCommGroup("probe-tp", (0, 1), transport, fabric_tier=tier.tier, link_semantics=tier.semantics,
                         effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(2))


@pytest.mark.parametrize("strict", (False, True), ids=("small", "bandwidth-visible"))
def test_collective_latency_strictly_scales_with_payload(request, replay: _ReplayFor, strict: bool):
    payloads = (262_144, 524_288, 1_048_576) if strict else (2, 16, 128, 2048, 8192, 32768)

    def generate(rng: Random) -> _Collective:
        return _Collective(rng.choice(_ARCHES), rng.choice(_DTYPES), rng.choice(payloads))

    def check(sample: _Collective) -> None:
        pipeline = replay(sample.arch)
        group = _comm_group(pipeline.plan.hardware_env)

        def measure(amount: int) -> EvaluatedKernelReceipt:
            spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=amount,
                                        dtype=parse_dtype_code(sample.dtype), algorithm="ring")
            return pipeline.measure(_kernel("collectives", spec, "allreduce", "HcclAllReduce", launch_path="hccl",
                                            group=group))

        low, high = measure(sample.payload_bytes), measure(2 * sample.payload_bytes)
        assert low.link_bytes > 0 and high.link_bytes == 2 * low.link_bytes
        _monotone(low, high, "payload_bytes", strict=strict)

    _run(request, generate, check,
         lambda sample: _shrink_fields(sample, _Collective(sample.arch, "bf16", payloads[0])), examples=16)


@dataclass(frozen=True, slots=True)
class _Transport:
    arch: _Arch
    dtype: _Dtype
    num_tokens: int
    hidden: int
    top_k: int


def _transport(
    sample: _Transport, phase: Literal["prefill", "decode"], scenario: ResolvedScenario,
) -> tuple[int, float]:
    # Compose and lower from requests so the guard covers construction of the
    # route witness and the transport leaf's consumption of that witness.
    wl_req: DecodeRequest | PrefillRequest = (
        PrefillRequest(bs=1, prompt_len=sample.num_tokens)
        if phase == "prefill"
        else DecodeRequest(bs=sample.num_tokens, ctx=16)
    )
    _, spine, plan = _compile_scenario(
        scenario, wl_req, scope="body",
    )
    (dispatch,) = (op for _, ops in plan.kernels_by_rank for op in ops
                   if isinstance(op.spec, MoeDispatchKernelSpec) and op.spec.stage == "dispatch")
    assert dispatch.hccl_group.present and len(dispatch.hccl_group.value.ranks) == 2
    # The isolated dispatch receives the same payload at its external input boundary.
    inputs = tuple(replace(port, producer_op_id="", producer_port_name="") for port in dispatch.input_ports)
    isolated = replace(dispatch, input_ports=inputs, data_deps=(), control_deps=(), stream_overlap=EMPTY_SLOT)
    row = _Replay(spine, plan).measure(isolated)
    return row.link_bytes, row.duration_us


def _transport_scenario(sample: _Transport) -> ResolvedScenario:
    heads = max(8, sample.hidden // 128)
    shape = _ModelShape(sample.hidden, 1, 16, 1024, sample.dtype, heads, 2)
    return _resolve_inline_scenario(
        shape.config(top_k=sample.top_k),
        _SKUS[sample.arch],
        num_devices=2,
        tp=2,
        dp=1,
        ep=2,
        sp=True,
        moe_comm_mode="alltoall",
        fused_mc2=0,
        graph_capture="eager",
    )


# Each case compiles both phases for twelve full multi-die payload pairs.
@pytest.mark.case_timeout(30)
@pytest.mark.parametrize("axis", ("num_tokens", "top_k", "hidden"))
@pytest.mark.parametrize("strict", (False, True), ids=("small", "bandwidth-visible"))
def test_moe_transport_preserves_assignment_payload(request, axis: str, strict: bool):
    # At the 128 KiB threshold, A3 can still fit both payloads inside a
    # 4.49 us invocation. Use at least 1 MiB for the strict latency probe.
    token_counts = (256, 384) if strict else (2, 4, 8, 12, 64)
    hidden_sizes = (4096, 6144) if strict else (512, 1024, 2048)

    def generate(rng: Random) -> _Transport:
        return _Transport(rng.choice(_ARCHES), rng.choice(_DTYPES), rng.choice(token_counts),
                          rng.choice(hidden_sizes), rng.choice((2, 4)))

    def check(sample: _Transport) -> None:
        bigger = replace(sample, **{axis: 2 * getattr(sample, axis)})
        phase = "prefill" if axis == "num_tokens" else "decode"
        scenario = _transport_scenario(sample)
        low_bytes, low_us = _transport(sample, phase, scenario)
        high_bytes, high_us = _transport(
            bigger, phase, scenario if axis == "num_tokens" else _transport_scenario(bigger),
        )
        # Two TP source ranks partition assignments once. Half of each source's
        # BF16/FP16 rows go to its peer. The receipt prices one representative.
        expected = sample.num_tokens * sample.top_k * sample.hidden * 2 // (2 * 2)
        assert (low_bytes, high_bytes) == (expected, 2 * expected), (
            f"doubling {axis}: dispatch wire bytes {low_bytes} -> {high_bytes}, expected {expected} -> {2 * expected}"
        )
        assert low_us > 0
        assert (high_us > low_us if strict else high_us + _EPS_US >= low_us), (
            f"doubling {axis}: dispatch prediction {low_us:.9g} -> {high_us:.9g} us "
            f"for {low_bytes} -> {high_bytes} wire bytes"
        )

    def shrink(sample: _Transport) -> Iterator[_Transport]:
        minimum = _Transport(sample.arch, "bf16", token_counts[0], hidden_sizes[0], 2)
        if sample != minimum:
            yield minimum
        yield from _shrink_fields(sample, minimum)

    _run(request, generate, check, shrink)
