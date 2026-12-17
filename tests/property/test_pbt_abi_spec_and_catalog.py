# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property guards for simulator ABI admission, draft execution and catalog coverage."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from traceback import extract_tb
from typing import Literal, TypeVar

import pytest
from mindie_agent.contracts.abi_registry import all_registry_templates
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SCATTER_PA_KV_CACHE
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.cli import main as sim_cli_main
from mindie_agent.sim.export import matrix_projection as matrix_origin
from mindie_agent.sim.export.bundle import project_sealed_winner, seal_delivery
from mindie_agent.sim.export.kernel_catalog import classify_macro_module, classify_submodule
from mindie_agent.sim.frontend.driver import (
    admit_and_compile_step,
    audit_post_lowering_capture,
    compile_logical_step,
)
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, project_origin_step
from mindie_agent.sim.ir.bindings import DTypeCode, KernelId, RuntimeEnvSemantics, canonical_sha256
from mindie_agent.sim.ir.hub_contracts import (
    AbiPinBinding,
    LayerQuantBinding,
    StackBindingPolicy,
    validate_executable_abi,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.pipeline_schedule import KernelMicroarchTelemetry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CONFIG_DIR, list_models, load_model
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandLayout, OperandPortSig
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.common import CapabilityGap, ModelingError
from mindie_agent.sim.schema.datapath import SourceRef, datapath_for_die
from mindie_agent.sim.schema.report import NS_PER_US, KernelBinding
from mindie_agent.sim.schema.step import NS_PER_SECOND, StepEvaluation, resolve_arch_family_tag
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
)
from tests.property._pbt import PropertyFailure, for_all, get_seed

pytestmark = pytest.mark.tier1

_Arch = Literal["A2", "A3", "A5"]
_Method = Literal["mtp", "eagle3", "dflash", "ngram"]
_T = TypeVar("_T")

_ARCHES: tuple[_Arch, ...] = ("A2", "A3", "A5")
_ARCH_TO_SKU: dict[_Arch, str] = {
    "A2": "Ascend910B4",
    "A3": "Ascend910_9362",
    "A5": "Ascend950DT_9582",
}
_SMALL_CONTEXTS = (32, 64, 128, 256)
_BATCHES = (1, 2, 4)
_EXAMPLES = 12
_QFA_PROVIDER = "cann_ops_transformer.ops.quant_flash_attn"
_TRANSFORMER_WHEEL = frozenset({"cann_ops_transformer"})


def _draw_in_cycles(draw: Callable[[Random, _T], _T], anchors: tuple[_T, ...]) -> Callable[[Random], _T]:
    """Visit each valid stratum before borrowing another example from it."""
    pending: list[_T] = []

    def generate(rng: Random) -> _T:
        if not pending:
            pending.extend(anchors)
            rng.shuffle(pending)
        return draw(rng, pending.pop())

    return generate


def _positive_step(result: StepEvaluation) -> None:
    assert isfinite(result.span_ms) and result.span_ms > 0, result.span_ms
    assert result.operators, "an evaluated step must include executable operators"


def _small_qwen_config(name: str, hidden: int, layers: int) -> dict[str, object]:
    return {
        "name": name, "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden, "intermediate_size": hidden * 3,
        "num_hidden_layers": layers, "num_attention_heads": hidden // 128,
        "num_key_value_heads": 2, "head_dim": 128, "max_position_embeddings": 4096,
        "vocab_size": 32768, "tie_word_embeddings": False, "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16",
    }


# Physical graph lowering builds the caller port signatures. These deployment
# strata exercise real stack routes for the affected silicon operators.
@dataclass(frozen=True, slots=True)
class _AbiRoute:
    arch: _Arch
    model: str
    quant: str
    kv_dtype: str
    tp: int = 1
    dp: int = 1
    ep: int = 1
    sp: bool = False
    flashcomm1: bool = False


@dataclass(frozen=True, slots=True)
class _AbiSample:
    route: _AbiRoute
    context: int
    tokens: int
    batch: int
    hidden_size: int = 0


@dataclass(frozen=True, slots=True)
class _AbiProbe:
    phase: Literal["prefill", "decode"]
    layers: int
    symbols: frozenset[str]
    routes: tuple[_AbiRoute, ...]
    implementation: str = ""
    min_tokens: int = 1


_ABI_PROBES = {
    "paged_cache": _AbiProbe(
        "decode", 1, frozenset({SCATTER_PA_KV_CACHE, "aclnnScatterPaKvCache"}),
        (
            *(_AbiRoute(arch, "qwen3-8b", "bf16", "bf16") for arch in _ARCHES),
            _AbiRoute("A2", "qwen3-8b", "w8a8", "int8", tp=2),
            _AbiRoute("A3", "qwen3-32b", "w8a8", "int8", tp=4),
        ),
    ),
    "gdn_gating": _AbiProbe(
        "prefill", 1, frozenset({"fused_gdn_gating_kernel"}),
        (
            _AbiRoute("A2", "qwen3.5-27b", "bf16", "bf16"),
            _AbiRoute("A3", "qwen3.5-27b", "bf16", "bf16", tp=2),
            _AbiRoute("A5", "qwen3.5-27b", "bf16", "bf16", tp=4),
        ),
    ),
    "sp_allgather": _AbiProbe(
        "prefill", 1, frozenset({"HcclAllGather"}),
        (
            _AbiRoute("A2", "qwen3.5-27b", "bf16", "bf16", tp=2, sp=True, flashcomm1=True),
            _AbiRoute("A3", "qwen3.5-27b", "bf16", "bf16", tp=4, sp=True, flashcomm1=True),
            _AbiRoute("A5", "qwen3.5-27b", "bf16", "bf16", tp=4, dp=2, sp=True, flashcomm1=True),
        ),
        min_tokens=16,
    ),
    "qfa_tnd": _AbiProbe(
        "prefill", 1, frozenset({"aclnnQuantFlashAttn"}), (
            _AbiRoute("A5", "qwen3-8b", "mxfp8", "mxfp8", tp=2),
            _AbiRoute("A5", "qwen3-8b", "mxfp4", "mxfp8", tp=4),
        ),
        implementation="qfa_mxfp8_tnd", min_tokens=32,
    ),
    "hc_moe_combine": _AbiProbe(
        "decode", 1, frozenset({"_hc_combine_kernel"}),
        (
            _AbiRoute("A5", "qwen3.8-flash-next", "bf16", "bf16", tp=2, ep=2),
            _AbiRoute("A5", "qwen3.8-flash-next", "mxfp8_mxfp4", "mxfp8", dp=2, ep=2),
        ),
    ),
    "small_h_matmul": _AbiProbe(
        "decode", 1, frozenset({"aclnnMatmul"}),
        tuple(_AbiRoute(arch, "small-qwen3", "bf16", "bf16", tp=2) for arch in _ARCHES),
    ),
}


def _abi_sample(rng: Random, anchor: _AbiSample, probe: _AbiProbe) -> _AbiSample:
    ratio = anchor.route.tp if anchor.route.sp else 1
    return replace(
        anchor,
        context=rng.choice(_SMALL_CONTEXTS),
        tokens=probe.min_tokens + rng.randrange(4) * ratio if probe.phase == "prefill" else 1,
        batch=rng.choice(_BATCHES),
        hidden_size=rng.choice((256, 512, 1024)) if anchor.hidden_size else 0,
    )


def _shrink_abi(sample: _AbiSample, probe: _AbiProbe) -> Iterator[_AbiSample]:
    if sample.context > _SMALL_CONTEXTS[0]:
        yield replace(sample, context=_SMALL_CONTEXTS[0])
    if sample.tokens > probe.min_tokens:
        yield replace(sample, tokens=probe.min_tokens)
    if sample.batch > 1:
        yield replace(sample, batch=1)
    if sample.hidden_size > 256:
        yield replace(sample, hidden_size=256)


@pytest.mark.parametrize("probe_id", _ABI_PROBES)
def test_pbt_valid_silicon_abi_acceptance(probe_id: str) -> None:
    probe = _ABI_PROBES[probe_id]

    def check(sample: _AbiSample) -> None:
        route = sample.route
        sku = _ARCH_TO_SKU[route.arch]
        with TemporaryDirectory(prefix="mindie-pbt-abi-") as stage:
            if sample.hidden_size:
                cfg_path = Path(stage) / "config.json"
                cfg_path.write_text(
                    json.dumps(_small_qwen_config(route.model, sample.hidden_size, probe.layers)),
                    encoding="utf-8",
                )
                model_ref = str(cfg_path)
            else:
                model_ref = route.model
            spec = SimulationSpec(
                model=model_ref,
                hardware=HardwareTarget(sku=sku, num_devices=route.tp * route.dp),
                parallel=ParallelSpec(
                    tp=route.tp, dp=route.dp, ep=route.ep, pp=1,
                    sp=True if route.sp else UNSET,
                ),
                env=RuntimeEnv(
                    cann_version="26.2.rc1" if probe_id == "qfa_tnd" else "9.3",
                    installed_providers=_TRANSFORMER_WHEEL if probe_id == "qfa_tnd" else UNSET,
                ),
                opt=OptimizationSpec(
                    quant=route.quant,
                    kv_cache_dtype=route.kv_dtype,
                    flashcomm1=True if route.flashcomm1 else UNSET,
                ),
                workload=WorkloadSpec(
                    prompt_tokens=sample.context + sample.tokens,
                    output_tokens=4,
                    concurrency=sample.batch,
                ),
                expert=ExpertOverrides(layers=probe.layers),
                admission_tier="structural_probe",
            )
            scenario = resolve_scenario(spec, enforce_production_admission=False)
            if sample.hidden_size:
                scenario = replace(scenario, model_spec=replace(scenario.model_spec, name=route.model))
        wl_req = (
            PrefillRequest(bs=sample.batch, prompt_len=sample.tokens)
            if probe.phase == "prefill"
            else DecodeRequest(bs=sample.batch, ctx=sample.context)
        )
        resolved_step = resolve_step(scenario, wl_req)
        compiled = compile_logical_step(resolved_step)
        built_graph = compiled.build_result
        snapshot = (
            Slot.of(load_cann_abi_snapshot("A5", "26.2.rc1", installed_providers=_TRANSFORMER_WHEEL))
            if probe_id == "qfa_tnd" else EMPTY_SLOT
        )
        body_req = replace(built_graph.request, scope="body")
        spine = CanonicalOriginSpine(
            built_graph.deployment.as_case(),
            abi_snapshot=snapshot,
            primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
            resource_fusion=False,
        )
        env = spine.resolve_environment(body_req, scenario=built_graph.deployment.contract)
        assert env.hardware.soc_arch == route.arch
        graph = compiled.verified_program.graph
        assert (graph.parallel.tp, graph.parallel.dp, graph.parallel.ep) == (route.tp, route.dp, route.ep)
        if route.sp:
            assert graph.parallel.sp
        raw_plan = spine.compile_logical_program(
            compiled.verified_program,
            environment=env,
            request=body_req,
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
        matching = [
            kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
            if kernel.abi_binding.aclnn_symbol in probe.symbols
            and (not probe.implementation or kernel.abi_binding.implementation_id == probe.implementation)
        ]
        assert matching, f"expected executable ABI {probe.symbols} {probe.implementation}"
        for kernel in matching:
            binding = kernel.validate_executable_abi()
            assert binding.abi_available and binding.abi_id
        if probe_id == "sp_allgather":
            assert any(kernel.spec.kind == "collective" and kernel.spec.comm_axis in {"tp", "sp"}
                       and kernel.occurrence_key[-1].startswith("s0.l0.") for kernel in matching)
        if probe_id == "small_h_matmul":
            assert any(
                isinstance(kernel.spec, MatrixKernelSpec) and kernel.spec.m == sample.batch
                and kernel.spec.k == sample.hidden_size
                for kernel in matching
            )

    hidden = 256 if probe_id == "small_h_matmul" else 0
    anchors = tuple(_AbiSample(route, _SMALL_CONTEXTS[0], probe.min_tokens, 1, hidden) for route in probe.routes)
    for_all(
        _draw_in_cycles(lambda rng, anchor: _abi_sample(rng, anchor, probe), anchors),
        check, examples=_EXAMPLES, name=f"test_pbt_valid_silicon_abi_acceptance[{probe_id}]",
        shrink=lambda sample: _shrink_abi(sample, probe),
    )


@dataclass(frozen=True, slots=True)
class _UnknownOp:
    arch: _Arch
    prefix: str
    suffix: int
    caller_pin: bool

    @property
    def symbol(self) -> str:
        return f"{self.prefix}_{self.suffix:x}"


def _dense_query(arch: _Arch, sku: str, symbol: str, version: str) -> AbiQueryKey:
    def port(role: str, shape: tuple[int, ...], *, quant: str = "dense") -> OperandPortSig:
        return OperandPortSig.create(role, "bf16", "ND", False, shape, quant, (), "none", ())

    return AbiQueryKey.create(
        soc_arch=arch, sku_id=sku, abi_id=symbol, graph_motif="dense_matmul",
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=(port("x1", (1, 128)), port("x2", (128, 128))),
        outputs=(port("y", (1, 128), quant="none"),),
        rank_placement="local", world_size=1, comm_group_id="none", comm_domain_width=1,
        comm_dtype="none", reduction_kind="none", activation_kind="none", activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0,
        top_k=0, moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=frozenset(), stack_or_cann_version=version,
    )


def test_pbt_qfa_tnd_binds_the_wheel_abi() -> None:
    base_hw = resolve_hardware_env("A5")
    hw = replace(base_hw, runtime_env=Slot.of(RuntimeEnvSemantics(
        parse_cann_version("26.2.rc1"), installed_providers=_TRANSFORMER_WHEEL,
    )))
    snapshot = load_cann_abi_snapshot("A5", "26.2.rc1", installed_providers=_TRANSFORMER_WHEEL)

    def check(tokens: int) -> None:
        # TND is selected above the 80-row head-group budget. For this
        # one-request call each page has 512 rows, one KV head and 128 channels.
        def mx(role: str, layout: OperandLayout, shape: tuple[int, ...]) -> OperandPortSig:
            return OperandPortSig.create(role, "fp8_e4m3fn", layout, False, shape,
                                  "mx_fp8", (32,), "fp8_e8m0", ())

        def raw(role: str, dtype: str, layout: OperandLayout, shape: tuple[int, ...]) -> OperandPortSig:
            return OperandPortSig.create(role, dtype, layout, False, shape, "none", (), "none", ())

        query_shape = (tokens, 8, 128)
        operands = (
            mx("q", "TND", query_shape),
            mx("k", "PA_NZ", (2, 1, 4, 512, 32)),
            mx("v", "PA_NZ", (2, 1, 4, 512, 32)),
            raw("q_descale", "fp8_e8m0", "TND", (tokens, 8, 2, 2)),
            raw("k_descale", "fp8_e8m0", "PA_NZ", (2, 1, 2, 512, 2)),
            raw("v_descale", "fp8_e8m0", "PA_NZ", (2, 1, 2, 512, 2)),
            raw("block_table", "int32", "ND", (1, 2)),
        )
        query = replace(
            _dense_query("A5", hw.canonical_sku, _QFA_PROVIDER, snapshot.cann_version.raw_version),
            graph_motif="quant_flash_attn_mxfp8", kv_cache_dtype="mxfp8",
            operands=operands, outputs=(raw("attn_out", "bf16", "TND", query_shape),),
        )
        node = LogicalOpNode(
            "s0.l0.attention", "attention", 0, "prefill", (), (), (), (), "attention",
            logical_attrs=LogicalOpAttributes(
                fa_quant_mode=Slot.of("mxfp8_qfa"),
                abi=Slot.of(LogicalAbiDeclaration(
                    local_gqa_ratio=Slot.of(8),
                    max_query_tokens=Slot.of(tokens),
                )),
            ),
        )
        binding = DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=node, hw=hw, cann_abi_snapshot=snapshot,
            stack_policy=StackBindingPolicy("vllm-ascend", "prefill", "colocated"),
            quant_binding=LayerQuantBinding(0, "bf16", "bf16", "mxfp8", "bf16", DTypeCode.MXFP8, "stack_default"),
            requested_layout="PA_NZ", abi_query=Slot.of(query),
        )
        assert validate_executable_abi(binding).implementation_id == "qfa_mxfp8_tnd"
        assert binding.abi_id == _QFA_PROVIDER and binding.aclnn_symbol == "aclnnQuantFlashAttn"

    for_all(
        lambda rng: rng.randint(11, 64), check, examples=_EXAMPLES,
        name="test_pbt_qfa_tnd_binds_the_wheel_abi",
        shrink=lambda tokens: (11,) if tokens > 11 else (),
    )


def test_pbt_unknown_operator_fails_closed() -> None:
    def check(sample: _UnknownOp) -> None:
        symbol = sample.symbol
        hw = resolve_hardware_env(sample.arch)
        snapshot = load_cann_abi_snapshot(sample.arch)
        assert not default_abi_registry().lookup(symbol, sample.arch)
        assert symbol not in snapshot.available_symbols
        kind = "matrix" if sample.caller_pin else symbol
        op = LogicalOpNode("s0.l0.projection", kind, 0, "decode", (), (), (), (), "body")
        policy = StackBindingPolicy(
            "vllm-ascend", "decode", "colocated",
            caller_pins=(AbiPinBinding(op.op_id, KernelId(symbol)),) if sample.caller_pin else (),
        )
        query = _dense_query(sample.arch, hw.canonical_sku, symbol, snapshot.cann_version.raw_version)
        rejected: CapabilityGap | None = None
        try:
            DefaultAbiCapabilityResolver().resolve_abi(
                logical_op=op, hw=hw, cann_abi_snapshot=snapshot, stack_policy=policy,
                quant_binding=LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default"),
                requested_layout="ND", abi_query=Slot.of(query),
            )
        except CapabilityGap as exc:
            rejected = exc
        # Use an assertion rather than pytest.raises so for_all can shrink an unexpected admission.
        assert rejected is not None, f"resolver admitted unregistered operator {symbol}"
        assert rejected.entry == "resolve_abi"
        expected = "caller_abi_unavailable" if sample.caller_pin else "executable_abi_unavailable"
        assert rejected.code == expected
        assert rejected.minimal_replay_input["selector"] == symbol
        assert rejected.to_dict().get("result_available") is False

    anchors = tuple(
        _UnknownOp(arch, prefix, 0, caller_pin)
        for arch in _ARCHES
        for prefix in ("aclnnFakeUnknownOp", "custom_unregistered_kernel")
        for caller_pin in (False, True)
    )
    for_all(
        _draw_in_cycles(lambda rng, anchor: replace(anchor, suffix=rng.getrandbits(64)), anchors),
        check, examples=24, name="test_pbt_unknown_operator_fails_closed",
        shrink=lambda sample: (replace(sample, suffix=0),) if sample.suffix else (),
    )


def _template_owners(
    templates: Iterable[AbiSignatureTemplate],
) -> dict[str, list[AbiSignatureTemplate]]:
    owners: dict[str, list[AbiSignatureTemplate]] = {}
    for template in templates:
        # Capture lookup ignores case and separators. A template may repeat its
        # own spelling in its aliases, but another template may not own it.
        keys = {re.sub(r"[^a-z0-9]", "", label.lower()) for label in (template.abi_id, *template.aliases)}
        for key in sorted(keys - {""}):
            owners.setdefault(key, []).append(template)
    return owners


def test_pbt_registry_ids_and_aliases_have_unique_owners() -> None:
    templates = all_registry_templates()
    assert templates

    def generate(rng: Random) -> tuple[int, ...]:
        return tuple(rng.sample(range(len(templates)), len(templates)))

    def check(indices: tuple[int, ...]) -> None:
        selected = tuple(templates[index] for index in indices)
        for key, owners in sorted(_template_owners(selected).items()):
            labels = tuple((owner.abi_id, owner.ecosystem) for owner in owners)
            assert len(owners) == 1, f"ABI registry name {key!r} has multiple owners: {labels}"

    def shrink(indices: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
        if len(indices) <= 2:
            return
        for key, owners in sorted(_template_owners(templates[index] for index in indices).items()):
            if len(owners) > 1:
                # Index the original entries so equal duplicated templates still
                # retain two distinct owners in the counterexample.
                pair = tuple(
                    index for index in indices
                    if key in _template_owners((templates[index],))
                )[:2]
                yield pair

    for_all(generate, check, examples=_EXAMPLES, name="test_pbt_registry_ids_and_aliases_have_unique_owners", shrink=shrink)


# Catalog and synthetic HF deployments select the same method through normal
# compose. Each neural test verifies that the timed step actually includes draft
# work, and n-gram must execute without a neural branch.
@dataclass(frozen=True, slots=True)
class _DraftTarget:
    model: str
    arch: _Arch
    tp: int = 1
    ep: int = 1
    layers: int = 4
    checkpoint: str = ""


@dataclass(frozen=True, slots=True)
class _DraftSample:
    target: _DraftTarget
    proposals: int
    context: int
    hidden_size: int


_CATALOG_DRAFTS: dict[_Method, tuple[_DraftTarget, ...]] = {
    "mtp": (
        _DraftTarget("deepseek-v3.2-prune-3l", "A3", tp=2, ep=2, layers=3),
        _DraftTarget("deepseek-v3.2", "A3", tp=4, ep=4),
        _DraftTarget("qwen3.5-27b", "A3", tp=2),
        _DraftTarget("qwen3.8-27b", "A5", tp=2),
    ),
    "eagle3": (
        _DraftTarget("qwen3-8b", "A3", tp=2, layers=36, checkpoint="redhatai/qwen3-8b-speculator.eagle3"),
        _DraftTarget("llama-3.1-8b", "A5", layers=8, checkpoint="yuhuili/eagle3-llama3.1-instruct-8b"),
        _DraftTarget("qwen3-32b", "A3", tp=2, layers=8, checkpoint="angelslim/qwen3-32b_eagle3"),
        _DraftTarget("qwen3-30b-a3b", "A5", tp=2, ep=2, layers=8, checkpoint="angelslim/qwen3-a3b_eagle3"),
    ),
    "dflash": (
        _DraftTarget("qwen3.8-27b", "A5", layers=64, checkpoint="z-lab/qwen3.8-27b-dflash2"),
        _DraftTarget("qwen3.5-27b", "A5", tp=2, layers=64, checkpoint="z-lab/qwen3.5-27b-dflash"),
    ),
    "ngram": (
        _DraftTarget("llama-3.1-8b", "A2", layers=1),
        _DraftTarget("qwen3-8b", "A3", tp=2, layers=1),
        _DraftTarget("qwen3.5-27b", "A5", tp=2, layers=1),
    ),
}


def _synthetic_hf_config(method: _Method, sample: _DraftSample) -> dict[str, object]:
    target = sample.target
    if method in {"eagle3", "dflash"}:
        # A local HF copy keeps the companion's required target geometry.
        # The loader must recognize it even when the directory has no model name.
        if target.model in CHECKPOINT_MODELS:
            config = dict(CHECKPOINT_MODELS[target.model])
        else:
            config = json.loads((CONFIG_DIR / f"{target.model}.json").read_text(encoding="utf-8"))
        config.pop("name", None)
        config.pop("_name_or_path", None)
        return config
    config = _small_qwen_config(target.model, sample.hidden_size, target.layers)
    if method == "mtp":
        config["num_nextn_predict_layers"] = 1
    return config


def _draft_contract(
    method: _Method, sample: _DraftSample, model: str | Path, *, evaluate: bool = True,
) -> None:
    target = sample.target
    spec = SimulationSpec(
        model=str(model),
        hardware=HardwareTarget(sku=_ARCH_TO_SKU[target.arch], num_devices=target.tp),
        parallel=ParallelSpec(tp=target.tp, ep=target.ep, dp=1, pp=1),
        env=RuntimeEnv(cann_version="9.3"),
        opt=OptimizationSpec(quant="bf16"),
        speculation=SpeculationSpec(
            method=method,
            draft_model=target.checkpoint if target.checkpoint else UNSET,
            proposal_tokens=sample.proposals,
            acceptance_length=1.0,
        ),
        workload=WorkloadSpec(
            # Leave room for another proposal after the fixed verify step.
            prompt_tokens=sample.context,
            output_tokens=2 * sample.proposals + 2,
            concurrency=1,
        ),
        expert=ExpertOverrides(layers=target.layers),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    if isinstance(model, Path):
        scenario = replace(scenario, model_spec=replace(scenario.model_spec, name=target.model))
    resolved_step = resolve_step(
        scenario, VerifyRequest(bs=1, ctx=sample.context, proposal_tokens=sample.proposals),
    )
    compiled = compile_logical_step(resolved_step)
    built_graph = compiled.build_result
    case = built_graph.deployment.as_case()
    assert resolve_speculative_proposals(case.runtime) == sample.proposals
    aux = case.model.auxiliary.value if case.model.auxiliary.present else None
    if method == "ngram":
        # Check the executed graph. A checkpoint can still carry an unused MTP head.
        assert compiled.verified_program.graph.speculative.method == "ngram"
        assert all(node.role != "draft" for _, nodes in compiled.verified_program.graph.nodes_by_rank for node in nodes)
    else:
        assert aux is not None
        draft_slot = aux.dspark if method == "dflash" else aux.mtp
        assert draft_slot.present and draft_slot.value.kind == method
        draft = draft_slot.value
        draft.validate()
        assert draft.layers == len(draft.layer_plans) > 0
        assert all(0 <= layer < case.model.layers for layer in draft.target_layer_ids)
        if target.checkpoint:
            assert dict(draft.source)["checkpoint_repo"].casefold() == target.checkpoint
        if method == "dflash":
            assert aux.mtp.present and aux.mtp.value.kind == "mtp"
            assert case.runtime.speculative_input.draft_mode == "dspark"

    if not evaluate:
        return
    spine = CanonicalOriginSpine(case, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    receipt = spine.evaluate(compiled.physical_plan, "model")
    result = project_origin_step(
        case,
        built_graph.request,
        compiled.environment,
        compiled.physical_plan,
        receipt,
        primitive_table=deployment_primitives(built_graph.step.scenario),
        logical_nodes=compiled.verified_program.graph.nodes_by_rank,
    )
    _positive_step(result)
    draft_rows = [
        row for row in result.operators
        if row.occurrence.op_id.startswith("draft")
        or (
            row.logical_op.present
            and (
                row.logical_op.value.role == "draft"
                or row.logical_op.value.logical_attrs.speculative_role.value_or("none") == "draft_step"
            )
        )
    ]
    assert bool(draft_rows) == (method != "ngram"), "executed draft scope disagrees with the requested method"


_DRAFT_TEST_PARAMS = (
    pytest.param("catalog", "mtp", None, id="catalog-mtp"),
    pytest.param("catalog", "eagle3", None, id="catalog-eagle3"),
    pytest.param("catalog", "dflash", 0, id="catalog-dflash-qwen3.8-27b"),
    pytest.param("catalog", "dflash", 1, id="catalog-dflash-qwen3.5-27b"),
    pytest.param("catalog", "ngram", None, id="catalog-ngram"),
    pytest.param("hf_config", "mtp", None, id="hf_config-mtp"),
    pytest.param("hf_config", "eagle3", None, id="hf_config-eagle3"),
    pytest.param("hf_config", "dflash", 1, id="hf_config-dflash-qwen3.5-27b"),
    pytest.param("hf_config", "ngram", None, id="hf_config-ngram"),
)


@pytest.mark.parametrize(("source", "method", "target_index"), _DRAFT_TEST_PARAMS)
@pytest.mark.case_timeout(360)  # Twelve independent native draft builds, including 64-layer targets.
def test_pbt_compatible_speculative_drafts(
    source: str, method: _Method, target_index: int | None, tmp_path: Path,
) -> None:
    if target_index is not None:
        targets = (_CATALOG_DRAFTS[method][target_index],)
    elif source == "catalog":
        targets = _CATALOG_DRAFTS[method]
    elif method == "eagle3":
        targets = tuple(t for t in _CATALOG_DRAFTS[method] if not t.model.startswith("llama"))
    else:
        layers = 2 if method == "mtp" else 1
        targets = tuple(_DraftTarget("local-qwen-draft-target", arch, layers=layers) for arch in ("A3", "A5"))

    # Compose and validate draft contracts across all 12 randomized draws;
    # execute the full model step once per distinct target (recorded only on
    # success so counterexample shrinking still executes evaluate_step).
    evaluated_targets: set[_DraftTarget] = set()

    def draw(rng: Random, anchor: _DraftSample) -> _DraftSample:
        return replace(
            anchor, proposals=rng.randint(1, 3), context=rng.choice(_SMALL_CONTEXTS),
            hidden_size=rng.choice((1024, 1536, 2048)) if anchor.hidden_size else 0,
        )

    def check(sample: _DraftSample) -> None:
        model: str | Path = sample.target.model
        if source == "hf_config":
            model = tmp_path / "config.json"
            model.write_text(json.dumps(_synthetic_hf_config(method, sample)), encoding="utf-8")
        should_eval = sample.target not in evaluated_targets
        if method == "mtp" and source == "hf_config":
            # num_nextn_predict_layers alone does not establish a native draft graph.
            with pytest.raises(ModelingError, match="^model_coverage_incomplete:partial:"):
                _draft_contract(method, sample, model, evaluate=should_eval)
            return
        if sample.target.model == "deepseek-v3.2-prune-3l":
            with pytest.raises(ModelingError, match="^speculative_contract_missing_real_draft_spec:method=mtp:"):
                _draft_contract(method, sample, model, evaluate=should_eval)
            return
        _draft_contract(method, sample, model, evaluate=should_eval)
        if should_eval:
            evaluated_targets.add(sample.target)

    def shrink(sample: _DraftSample) -> Iterator[_DraftSample]:
        if sample.proposals > 1:
            yield replace(sample, proposals=1)
        if sample.context > _SMALL_CONTEXTS[0]:
            yield replace(sample, context=_SMALL_CONTEXTS[0])
        if sample.hidden_size > 1024:
            yield replace(sample, hidden_size=1024)

    synthetic_width = 1024 if source == "hf_config" and method in {"mtp", "ngram"} else 0
    anchors = tuple(_DraftSample(target, 1, _SMALL_CONTEXTS[0], synthetic_width) for target in targets)
    label = f"{source}-{method}" if target_index is None else f"{source}-{method}-{targets[0].model}"
    for_all(
        _draw_in_cycles(draw, anchors), check, examples=_EXAMPLES,
        name=f"test_pbt_compatible_speculative_drafts[{label}]", shrink=shrink,
    )


@dataclass(frozen=True, slots=True)
class _CatalogSample:
    model: str
    tokens: int
    context: int
    phase: Literal["decode", "prefill"]
    layer_budget: int


_CATALOG_KEYS = tuple(sorted(BUILTIN_MODEL_KEYS))
_CATALOG_SHARD_SIZE = 4
_CATALOG_SHARDS = tuple(
    _CATALOG_KEYS[start : start + _CATALOG_SHARD_SIZE]
    for start in range(0, len(_CATALOG_KEYS), _CATALOG_SHARD_SIZE)
)


def _catalog_evaluates(sample: _CatalogSample) -> None:
    native = load_model(sample.model)
    assert len(native.layer_plans) == native.body_layers == native.layers > 0
    # Keep the first occurrence of each layer topology in the bounded prefix.
    # Repeating identical layers consumes CPU on the farm without adding ABI coverage.
    first_layer: dict[tuple[str, str, str, str, int, bool], int] = {}
    for layer in native.layer_plans[:sample.layer_budget]:
        signature = (layer.attention, layer.ffn, layer.architecture, layer.indexer_kind,
                     layer.compress_ratio, layer.window > 0)
        first_layer.setdefault(signature, layer.index)
    layers = max(first_layer.values()) + 1
    # Step5's region CSA kernel requires exactly one local KV head.
    tp = native.num_kv_heads if sample.model == "step-5-preview" else 1
    is_dit = native.lowering_hints.dit_config.present
    spec = SimulationSpec(
        model=sample.model,
        hardware=HardwareTarget(sku=_ARCH_TO_SKU["A5"], num_devices=tp),
        parallel=ParallelSpec(tp=tp, dp=1, ep=1, pp=1),
        env=RuntimeEnv(
            cann_version="9.3",
            installed_providers=_TRANSFORMER_WHEEL,
        ),
        speculation=SpeculationSpec(proposal_tokens=0),
        workload=WorkloadSpec(
            prompt_tokens=sample.tokens + sample.context,
            output_tokens=4,
            concurrency=1,
        ),
        expert=ExpertOverrides(
            layers=layers,
            diffusion_options=(("latent_patches", "32"), ("denoise_timesteps", "8")) if is_dit else UNSET,
        ),
        admission_tier="structural_probe",
    )
    rejected = {
        "bailing-v3": "model_shipping_architecture_unmerged:bailing_v3",
        "kimi-linear-48b-a3b": "kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate",
        "kimi-k3-dspark": "model_standalone_draft_unsupported:kimi-k3-dspark",
        "kimi-k3-dspark-block5": "model_standalone_draft_unsupported:kimi-k3-dspark-block5",
        "qwen3-vl-8b": "model_coverage_incomplete:partial:qwen3-vl-8b",
    }
    if sample.model in rejected:
        with pytest.raises(ModelingError) as refusal:
            resolve_scenario(spec, enforce_production_admission=False)
        assert str(refusal.value) == rejected[sample.model]
        return
    if sample.model in {"kimi-k2-thinking", "kimi-k2.5", "kimi-k2.6"}:
        with pytest.raises(ModelingError, match="^model_effective_quant_unsupported:w4a16$"):
            resolve_scenario(spec, enforce_production_admission=False)
        spec = spec.with_opt(quant="bf16")
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    wl_req = (
        DenoiseRequest(bs=1, latent_tokens=32, total_steps=8)
        if is_dit
        else (
            PrefillRequest(bs=1, prompt_len=sample.tokens)
            if sample.phase == "prefill"
            else DecodeRequest(bs=1, ctx=sample.context)
        )
    )
    compiled = admit_and_compile_step(resolve_step(scenario, wl_req), evaluate=True)
    case = compiled.build_result.deployment.as_case()
    assert len(case.model.layer_plans) == layers
    result = compiled.evaluated_origin.value
    assert isfinite(result.summary.step_span_ns) and result.summary.step_span_ns > 0
    assert result.kernels


def _shrink_catalog(sample: _CatalogSample) -> Iterator[_CatalogSample]:
    if sample.context > _SMALL_CONTEXTS[0]:
        yield replace(sample, context=_SMALL_CONTEXTS[0])
    if sample.tokens > 1:
        yield replace(sample, tokens=1)


def test_catalog_inventory_matches_packaged_models() -> None:
    assert _CATALOG_KEYS and len(_CATALOG_KEYS) == len(set(_CATALOG_KEYS))
    rows = list_models()
    assert len(rows) == len(_CATALOG_KEYS)
    assert {row["key"] for row in rows} == set(_CATALOG_KEYS) == (
        {path.stem for path in CONFIG_DIR.glob("*.json")} | CHECKPOINT_MODELS.keys()
    )


@pytest.mark.parametrize("keys", _CATALOG_SHARDS, ids=lambda keys: keys[0])
def test_pbt_catalog_every_model_evaluates(keys: tuple[str, ...]) -> None:
    # Partition the full inventory for the CPU farm. The randomized property
    # below separately probes longer prefixes and prefill geometry.
    rng = Random(get_seed())
    failures: list[str] = []
    for key in rng.sample(keys, len(keys)):
        try:
            for_all(
                lambda random, key=key: _CatalogSample(key, 1, random.choice(_SMALL_CONTEXTS), "decode", 4),
                _catalog_evaluates, examples=1, name=f"test_pbt_catalog_every_model_evaluates[{keys[0]}]",
                shrink=_shrink_catalog,
            )
        except PropertyFailure as exc:
            frames = extract_tb(exc.cause.__traceback__)
            last = frames[-1]
            failures.append(f"{exc}\nRaised at {Path(last.filename).name}:{last.lineno} in {last.name}")
    if failures:
        raise AssertionError("\n\n".join(failures))


def test_pbt_sampled_catalog_prefill_evaluates() -> None:
    for_all(
        lambda rng: _CatalogSample(rng.choice(_CATALOG_KEYS), rng.choice((16, 32, 64)), 0, "prefill", 4),
        _catalog_evaluates, examples=_EXAMPLES, name="test_pbt_sampled_catalog_prefill_evaluates",
        shrink=_shrink_catalog,
    )


@dataclass(frozen=True, slots=True)
class _MatrixSample:
    model: str
    arch: _Arch
    phase: Literal["decode", "prefill"]
    seq_len: int


_MATRIX_MODELS = ("llama-3.1-8b", "qwen3-8b", "deepseek-v2-lite", "qwen3-30b-a3b")


def _matrix_samples(rng: Random, anchor: _MatrixSample) -> _MatrixSample:
    return replace(anchor, phase=rng.choice(("prefill", "decode")), seq_len=rng.choice(_SMALL_CONTEXTS))


def _shrink_matrix(sample: _MatrixSample) -> Iterator[_MatrixSample]:
    if sample.seq_len > _SMALL_CONTEXTS[0]:
        yield replace(sample, seq_len=_SMALL_CONTEXTS[0])


def test_pbt_matrix_api_projects_embedding() -> None:
    def check(sample: _MatrixSample) -> None:
        sku = _ARCH_TO_SKU[sample.arch]
        arm = ParallelArmSpec.create("tp1", num_devices=Slot.of(1))
        sim_spec = SimulationSpec(
            model=sample.model,
            hardware=HardwareTarget(sku=sku, num_devices=1),
            parallel=ParallelSpec(tp=1, dp=1, ep=1, pp=1),
            env=RuntimeEnv(cann_version="9.3"),
            opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
            workload=WorkloadSpec(prompt_tokens=sample.seq_len, output_tokens=4, concurrency=1),
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        )
        scenario = resolve_scenario(sim_spec, enforce_production_admission=False)
        wl_req = (
            PrefillRequest(bs=1, prompt_len=sample.seq_len)
            if sample.phase == "prefill"
            else DecodeRequest(bs=1, ctx=sample.seq_len)
        )
        compiled = admit_and_compile_step(resolve_step(scenario, wl_req), evaluate=True)
        receipt = compiled.evaluated_origin.value
        built_graph = compiled.build_result
        bundle = project_sealed_winner(
            receipt,
            compiled.physical_plan,
            built_graph.request,
            deployment_mode="colocated",
            prompt_tokens=sample.seq_len,
            output_tokens=4,
            model_name=built_graph.deployment.contract.model.name,
        )
        phys_by_key = {
            k.occurrence_key: k
            for _, kernels in compiled.physical_plan.kernels_by_rank
            for k in kernels
        }
        logical_by_id = {
            (replica, node.op_id): node
            for replica, nodes in compiled.verified_program.graph.nodes_by_rank
            for node in nodes
        }
        arch_family = resolve_arch_family_tag(built_graph.deployment.as_case())
        enriched_ops = []
        for row, kernel in zip(bundle.operators, receipt.kernels, strict=True):
            phys = phys_by_key.get(kernel.occurrence_key)
            logical = logical_by_id.get((kernel.occurrence_key[0], kernel.occurrence_key[-1]))
            submod = classify_submodule(row.op_id, row.family)
            macro_mod = classify_macro_module(replace(row, submodule=submod))
            binding: Slot[KernelBinding] = EMPTY_SLOT
            shape, dtype, is_shipping = row.shape, row.dtype, False
            if phys is not None:
                abi = phys.abi_binding
                is_shipping = bool(
                    abi.abi_available and abi.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
                )
                binding = Slot.of(KernelBinding(
                    kernel_id=abi.aclnn_symbol or abi.abi_id or row.implementation,
                    backend="CANN",
                    arch_family=arch_family,
                    submodule=submod,
                    macro_module=macro_mod,
                    readiness="shipping" if is_shipping else "proposed_pr",
                    source_ref=Slot.of(SourceRef(
                        repository="cann",
                        revision="rc1",
                        relative_path=abi.abi_id or abi.aclnn_symbol or row.implementation,
                        source_sha256=canonical_sha256((abi.abi_id, abi.aclnn_symbol)),
                    )),
                    recipe_id=row.recipe,
                ))
                if phys.output_ports:
                    shape = tuple(int(d) for d in phys.output_ports[0].logical_shape)
                    dtype = phys.output_ports[0].dtype.value
            microarch = (
                kernel.microarch
                if kernel.microarch.present
                else Slot.of(KernelMicroarchTelemetry(roofline_ceiling_us=kernel.l_star_us))
            )
            bound_map = {
                "hbm": "memory_bound", "memory": "memory_bound", "memory_bound": "memory_bound",
                "cube": "cube_bound", "compute": "cube_bound", "cube_bound": "cube_bound",
                "vector": "vector_bound", "vector_bound": "vector_bound",
                "link": "link_bound", "comm": "link_bound", "link_bound": "link_bound",
                "host_h2d": "host_h2d_bound", "host_dma": "host_h2d_bound", "host_h2d_bound": "host_h2d_bound",
                "launch": "launch_bound", "launch_bound": "launch_bound",
            }
            enriched_ops.append(replace(
                row,
                submodule=submod,
                shape=shape,
                dtype=dtype,
                dominant_bound=bound_map.get((row.dominant_bound or "").strip().lower(), "launch_bound"),
                capture_mode="eager",
                ascend_kernel=kernel.aclnn_symbol or row.implementation,
                is_shipping_abi=is_shipping,
                microarch=microarch,
                mfu_pct=Metric.present(kernel.mfu * 100.0),
                vec_mfu_pct=Metric.present(kernel.vec_mfu * 100.0),
                mbu_pct=Metric.present(kernel.mbu * 100.0),
                read_mbu_pct=Metric.present(kernel.read_mbu * 100.0),
                write_mbu_pct=Metric.present(kernel.write_mbu * 100.0),
                link_util_pct=Metric.present(kernel.link_util * 100.0),
                logical_op=Slot.of(logical) if logical is not None else EMPTY_SLOT,
                physical_kernel=Slot.of(phys) if phys is not None else EMPTY_SLOT,
                kernel_binding=binding,
            ))
        dpath = datapath_for_die(built_graph.deployment.contract.hardware.dies[0])
        read_rate = float(dpath.require_hbm_read_bytes_per_s())
        write_rate = float(dpath.require_hbm_write_bytes_per_s())
        active_w = int(receipt.memory.weights_bytes)
        span_ns = receipt.summary.step_span_ns or round(receipt.summary.step_span_us * NS_PER_US)
        bus_s = active_w / max(1.0, read_rate)
        model_mbu = (100.0 * bus_s * NS_PER_SECOND / span_ns) if bus_s > 0 and span_ns > 0 else 0.0
        kpis = replace(
            bundle.kpi_receipt.value,
            active_weight_bytes=Metric.present(active_w),
            kv_read_bytes=Metric.present(0),
            kv_write_bytes=Metric.present(0),
            model_mbu_pct=Metric.present(model_mbu),
            model_hbm_peak_bytes_per_s=Metric.present(max(read_rate, write_rate)),
            model_traffic_ranks=(0,),
            link_util_pct=Metric.present(receipt.summary.link_util * 100.0),
            l_star_attainment_pct=Metric.present(receipt.summary.overlap_efficiency * 100.0),
        )
        bundle = replace(
            bundle,
            operators=tuple(enriched_ops),
            kpi_receipt=Slot.of(kpis),
            graph_capture_mode=built_graph.deployment.runtime.graph_capture_mode,
        )
        bundle = seal_delivery(bundle) if bundle.delivery is None else bundle
        nominal = HardwareNominalSpec.from_ascend_profile(sku, ascend_profiles()[sku])
        rows, rev, keys, step_sum, dag = matrix_origin.project_matrix_cell(
            bundle,
            parsed_case=built_graph.deployment.as_case(),
            topology=Topology(built_graph.deployment.contract.hardware, built_graph.deployment.runtime.parallel),
            step_req=built_graph.request,
            cell_id=compiled.resolved_digest,
            model_id=sample.model,
            sku=sku,
            nominal_spec=nominal,
            phase=sample.phase,
            seq_len=sample.seq_len,
            cliff_kind="anchor",
            concurrency=1,
            arm=arm,
            arm_display_id=arm.arm_id,
            stage="before",
        )
        spec = MatrixSpec.create(
            models=(sample.model,), skus=(sku,), phases=(sample.phase,),
            seq_min=sample.seq_len, seq_max=sample.seq_len, anchor_ladder=(sample.seq_len,),
            auto_physical_cliffs=False, concurrencies=(1,), parallel_arms=(arm,),
            stages=("before",), quant_policy="bf16",
        )
        manifest = matrix_origin.finalize_operator_matrix_manifest(
            spec=spec,
            nominal_specs={sku: nominal},
            cliffs=(),
            hbm_receipts=(),
            rows=rows,
            step_summaries=(step_sum,),
            reverse_index=rev,
            canonical_keys=keys,
            step_dags={step_sum.cell_id: dag},
        )
        (step,) = manifest.step_summaries
        sim_us = step.sim_step_us.value if isinstance(step.sim_step_us, Metric) else step.sim_step_us
        assert step.admissible and isfinite(sim_us) and sim_us > 0
        embedding = [row for row in manifest.rows if row.op_id == "embedding"]
        assert embedding
        for row in embedding:
            assert row.bench_builder == "vocab_embedding"
            stage0_us = (
                row.per_call_stage0_us.value
                if isinstance(row.per_call_stage0_us, Metric)
                else row.per_call_stage0_us
            )
            assert isfinite(stage0_us) and stage0_us > 0

    anchors = tuple(_MatrixSample(model, "A5", "decode", 32) for model in _MATRIX_MODELS)
    for_all(
        _draw_in_cycles(_matrix_samples, anchors), check, examples=_EXAMPLES,
        name="test_pbt_matrix_api_projects_embedding", shrink=_shrink_matrix,
    )


def test_pbt_matrix_cli_exports_embedding(capsys: pytest.CaptureFixture[str]) -> None:
    def check(sample: _MatrixSample) -> None:
        len_flag = "--prompt-len" if sample.phase == "prefill" else "--ctx"
        status = sim_cli_main([
            "explain", "--model", sample.model, "--hardware", _ARCH_TO_SKU[sample.arch],
            "--phase", sample.phase, len_flag, str(sample.seq_len), "--layers", "1",
            "--quant", "bf16", "--admission-tier", "structural_probe", "--stdout-only", "--json",
        ])
        captured = capsys.readouterr()
        assert status == 0, (captured.out, captured.err)
        envelope = json.loads(captured.out)
        assert envelope["outcome"] == "succeeded" and envelope["is_error"] is False, envelope
        payload = envelope["payload"]
        assert payload["schema"] == "mindie-sim.explain/2"
        prediction = payload["prediction"]
        assert isfinite(prediction["span_ms"]) and prediction["span_ms"] > 0

    anchors = tuple(_MatrixSample(model, "A5", "prefill", 32) for model in _MATRIX_MODELS)
    for_all(
        _draw_in_cycles(_matrix_samples, anchors), check, examples=_EXAMPLES,
        name="test_pbt_matrix_cli_exports_embedding", shrink=_shrink_matrix,
    )
