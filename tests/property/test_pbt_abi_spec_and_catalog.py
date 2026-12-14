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
from traceback import extract_tb
from typing import Literal, TypeVar

import pytest
from mindie_agent.contracts.abi_registry import all_registry_templates
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SCATTER_PA_KV_CACHE
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.cli.matrix import matrix_main
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.hub_contracts import (
    LayerQuantBinding,
    StackBindingPolicy,
    validate_executable_abi,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CONFIG_DIR, list_models, load_model
from mindie_agent.sim.public.reporting import build_operator_matrix
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandLayout, OperandPortSig
from mindie_agent.sim.schema.bench_matrix import MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.common import CapabilityGap
from mindie_agent.sim.schema.step import StepEvaluation, StepRequest
from tests.property._pbt import PropertyFailure, for_all, get_seed

pytestmark = pytest.mark.tier1

_Arch = Literal["A2", "A3", "A5"]
_Method = Literal["mtp", "eagle3", "dflash", "ngram"]
_T = TypeVar("_T")

_ARCHES: tuple[_Arch, ...] = ("A2", "A3", "A5")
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
        "decode", 1, frozenset({SCATTER_PA_KV_CACHE}),
        (
            *(_AbiRoute(arch, "qwen3-8b", "bf16", "bf16") for arch in _ARCHES),
            _AbiRoute("A2", "qwen3-8b", "w8a8", "int8", tp=2),
            _AbiRoute("A3", "qwen3-32b", "w8a8", "int8", tp=4),
        ),
    ),
    "gdn_gating": _AbiProbe(
        "decode", 1, frozenset({"fused_gdn_gating_kernel"}),
        (
            _AbiRoute("A2", "qwen3.5-27b", "bf16", "bf16"),
            _AbiRoute("A3", "qwen3.5-27b", "bf16", "bf16", tp=2),
            _AbiRoute("A5", "qwen3.5-27b", "bf16", "bf16", tp=4),
        ),
    ),
    "sp_allgather": _AbiProbe(
        "prefill", 1, frozenset({"HcclAllGather"}),
        (
            _AbiRoute("A2", "qwen3-8b", "bf16", "bf16", tp=2, sp=True, flashcomm1=True),
            _AbiRoute("A3", "qwen3-32b", "bf16", "bf16", tp=4, sp=True, flashcomm1=True),
            _AbiRoute("A5", "qwen3-8b", "bf16", "bf16", tp=4, dp=2, sp=True, flashcomm1=True),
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
        model = (
            _small_qwen_config(route.model, sample.hidden_size, probe.layers)
            if sample.hidden_size else route.model
        )
        case = compose_case(model, route.arch, options={
            "layers": probe.layers, "quant": route.quant, "kv_cache_dtype": route.kv_dtype,
            "tp": route.tp, "dp": route.dp, "ep": route.ep, "num_devices": route.tp * route.dp,
            "sp": route.sp, "enable_flashcomm1": route.flashcomm1,
            "prompt_tokens": sample.context + sample.tokens, "output_tokens": 4,
            "concurrency": sample.batch,
        })
        request = StepRequest(
            probe.phase, tokens=sample.tokens, context=sample.context,
            sequences=sample.batch, scope="body",
        )
        snapshot = (
            Slot.of(load_cann_abi_snapshot("A5", "26.2.rc1", installed_providers=_TRANSFORMER_WHEEL))
            if probe_id == "qfa_tnd" else EMPTY_SLOT
        )
        spine = CanonicalOriginSpine(case, abi_snapshot=snapshot)
        env = spine.resolve_environment(request)
        assert env.hardware.soc_arch == route.arch
        graph = spine.build_logical_graph(request, env)
        assert (graph.parallel.tp, graph.parallel.dp, graph.parallel.ep) == (route.tp, route.dp, route.ep)
        if route.sp:
            assert graph.parallel.sp
        plan = spine.compile_physical_plan(graph, env.hardware)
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
            assert any("sp_" in kernel.occurrence_key[-1] for kernel in matching)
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
    hw = resolve_hardware_env("A5")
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
            caller_pins=((op.op_id, symbol),) if sample.caller_pin else (),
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
    case = compose_case(model, target.arch, options={
        "layers": target.layers, "tp": target.tp, "ep": target.ep, "dp": 1,
        "num_devices": target.tp, "quant": "bf16",
        # Leave room for another proposal after the fixed verify step.
        "prompt_tokens": sample.context, "output_tokens": 2 * sample.proposals + 2,
        "mtp_proposal_tokens": sample.proposals, "mtp_acceptance_length": 1.0,
        "spec_method": method,
    })
    assert resolve_speculative_proposals(case.runtime) == sample.proposals
    aux = case.model.auxiliary
    if method == "ngram":
        assert aux is None or (aux.mtp is None and aux.dspark is None)
    else:
        assert aux is not None
        draft = aux.dspark if method == "dflash" else aux.mtp
        assert draft is not None and draft.kind == method
        draft.validate()
        assert draft.layers == len(draft.layer_plans) > 0
        assert all(0 <= layer < case.model.layers for layer in draft.target_layer_ids)
        if target.checkpoint:
            assert dict(draft.source)["checkpoint_repo"].casefold() == target.checkpoint
        if method == "dflash":
            assert aux.mtp is not None and aux.mtp.kind == "mtp"
            assert case.runtime.speculative_input.draft_mode == "dspark"

    if not evaluate:
        return
    request = StepRequest("decode", tokens=sample.proposals + 1, context=sample.context, scope="model")
    result = evaluate_step(case, request)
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
    pytest.param("catalog", "dflash", 0, marks=pytest.mark.case_timeout(45), id="catalog-dflash-qwen3.8-27b"),
    pytest.param("catalog", "dflash", 1, marks=pytest.mark.case_timeout(45), id="catalog-dflash-qwen3.5-27b"),
    pytest.param("catalog", "ngram", None, id="catalog-ngram"),
    pytest.param("hf_config", "mtp", None, id="hf_config-mtp"),
    pytest.param("hf_config", "eagle3", None, id="hf_config-eagle3"),
    pytest.param("hf_config", "dflash", 1, marks=pytest.mark.case_timeout(45), id="hf_config-dflash-qwen3.5-27b"),
    pytest.param("hf_config", "ngram", None, id="hf_config-ngram"),
)


@pytest.mark.parametrize(("source", "method", "target_index"), _DRAFT_TEST_PARAMS)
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
    options: dict[str, object] = {
        "layers": layers, "tp": tp, "dp": 1, "ep": 1, "num_devices": tp,
        "prompt_tokens": sample.tokens + sample.context, "output_tokens": 4,
        "mtp_proposal_tokens": 0,
    }
    if native.lowering_hints.dit_config.present:
        options["diffusion_options"] = {"latent_patches": 32, "denoise_timesteps": 8}
        request = StepRequest("denoise_step", tokens=32, scope="model")
    else:
        request = StepRequest(sample.phase, tokens=sample.tokens, context=sample.context, scope="model")
    case = compose_case(sample.model, "A5", options=options)
    assert len(case.model.layer_plans) == layers
    # Resolve native quantized checkpoints with the optional transformer
    # operators installed in the sealed snapshot.
    snapshot = load_cann_abi_snapshot("A5", installed_providers=_TRANSFORMER_WHEEL)
    spine = CanonicalOriginSpine(case, abi_snapshot=snapshot)
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    result = spine.evaluate(plan, request.scope)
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
        spec = MatrixSpec.create(
            models=(sample.model,), skus=(sample.arch,), phases=(sample.phase,),
            seq_min=sample.seq_len, seq_max=sample.seq_len, auto_physical_cliffs=False,
            concurrencies=(1,), parallel_arms=(ParallelArmSpec.create("tp1", num_devices=Slot.of(1)),),
            stages=("before",), quant_policy="bf16",
        )
        manifest = build_operator_matrix(spec, layers=1)
        (step,) = manifest.step_summaries
        assert step.admissible and isfinite(step.sim_step_us) and step.sim_step_us > 0
        embedding = [row for row in manifest.rows if row.op_id == "embedding"]
        assert embedding
        for row in embedding:
            assert row.bench_builder == "vocab_embedding"
            assert isfinite(row.per_call_stage0_us) and row.per_call_stage0_us > 0

    anchors = tuple(_MatrixSample(model, "A5", "decode", 32) for model in _MATRIX_MODELS)
    for_all(
        _draw_in_cycles(_matrix_samples, anchors), check, examples=_EXAMPLES,
        name="test_pbt_matrix_api_projects_embedding", shrink=_shrink_matrix,
    )


def test_pbt_matrix_cli_exports_embedding(capsys: pytest.CaptureFixture[str]) -> None:
    def check(sample: _MatrixSample) -> None:
        status = matrix_main([
            "--models", sample.model, "--skus", sample.arch, "--phases", sample.phase,
            "--seq-range", str(sample.seq_len), "--parallel-arms", "tp1", "--layers", "1",
            "--quant", "bf16", "--no-auto-cliffs", "--no-fabric", "--stdout-only", "--quiet",
        ])
        captured = capsys.readouterr()
        assert status == 0, (captured.out, captured.err)
        envelope = json.loads(captured.out)
        assert envelope["outcome"] == "succeeded" and envelope["is_error"] is False, envelope
        payload = envelope["payload"]
        assert payload["model_count"] == payload["step_count"] == 1
        assert payload["row_count"] >= payload["unique_operator_count"] > 0

    anchors = tuple(_MatrixSample(model, "A5", "prefill", 32) for model in _MATRIX_MODELS)
    for_all(
        _draw_in_cycles(_matrix_samples, anchors), check, examples=_EXAMPLES,
        name="test_pbt_matrix_cli_exports_embedding", shrink=_shrink_matrix,
    )
