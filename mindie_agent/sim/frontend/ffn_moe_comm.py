# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MoE EP transport, MC2/MegaMoE fusion, and EPLB slot/routing builders for L5 frontend.

[Role] Emit typed SSA ``LogicalOpNode`` MoE communication & routing graphs: EPLB slot geometry,
  local/AllGather/AllToAll/AllToAllV/EP-AllToAll/staged-MC2/fused-MegaMoE transport, and prefill MC2.
[Invariants] Strictly L5; branches ONLY on ``effective_fused_mc2``; zero model-name branching (AG014).
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends only to caller-provided builder and node list.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE_BF16
from mindie_agent.sim.catalog.checkpoint_reader import (
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.quant import (
    apply_layer_quant_override,
    lookup_quant_recipe,
    projection_quant,
)
from mindie_agent.sim.ir.bindings import AxisName, DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec, MoeRoutingKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    FusedExpertTransportGeometry,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    ExpertAssignmentLedger,
    MatrixEpilogueContract,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import MoeTransportKind, TensorLayout, parse_scale_format
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.moe_transport import (
    Mc2StagedSpecBundle,
    MoeEpTokenPartition,
    build_mc2_staged_bundle,
    megamoe_quant_contract,
    patch_ep_collective_node,
    patch_mc2_staged_node,
    resolve_ep_load_estimate,
    resolve_ep_token_partition,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    build_ep_routing_realization as _build_ep_routing_impl,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.stack_solvers import SolvedParallelTopology, select_capture_bucket
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.tensors import TensorLayout as SchemaTensorLayout
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import LayerBuildContext, ReplicaBuildContext, make_op_family

MoeTransportMode = Literal[
    "local", "allgather", "alltoall", "alltoallv", "ep_alltoall", "mc2_staged", "megamoe",
]
ScaleFormat = DTypeCode | Literal["none"]
ContractLinearMethod = Literal[
    "dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none",
]
FfnQuantCategory = Literal[
    "dense_mlp", "dense_mlp.gate_up", "dense_mlp.down", "mlp",
    "routed_expert", "shared_expert", "shared_expert.gate_up", "shared_expert.down", "latent_moe",
]

_FLOAT_QUANT_FORMATS: frozenset[str] = frozenset({
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "float",
})
_CURATED_MATCHABLE_QUANTS: frozenset[str] = frozenset({
    "w8a8", "w8a8_dynamic", "w4a8", "w4a8_dynamic", "w8a8_mxfp8", "mxfp8", "w4a4_mxfp4", "mxfp4", "w4a8_mxfp",
})

_MEGAMOE_MAX_EP = 64
_MEGAMOE_TOP_K_LIMIT = 16
_MEGAMOE_WIDTH_ALIGN = 32
_MEGAMOE_A3_WEIGHTS = frozenset({"bf16", "int8", "int4"})
_MEGAMOE_A5_WEIGHTS = frozenset({"bf16", "int8", "int4", "mxfp8", "mxfp4", "fp4_e2m1"})
_MEGAMOE_A5_MX_WEIGHTS = frozenset({"mxfp8", "mxfp4", "fp8_e4m3", "fp4_e2m1"})
_MEGAMOE_ALLOWED_ACTS = frozenset({"silu", "swiglu", "situ"})
_MC2_TOKENS_PER_RANK_LIMIT = 512
_A2_MC2_MAX_EXPERTS_PER_RANK = 24
_A2_MC2_MIN_WORLD_SIZE = 16
_INT32_BYTES = 4
_A5_STATUS_REC_BYTES = 8
_DISPATCH_FFN_BF16_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    source_sha256="b22b033d36406958bdf87de1489d207377836b0dfbfbc17148743952ddd35094",
).to_declaration("DispatchFFNCombineBF16")


@dataclass(frozen=True, slots=True)
class LinearQuantPlan:
    tag: str
    weight_dtype: DTypeCode
    act_quant_kind: Literal["none", "dynamic_quant", "static_quant", "dynamic_mx_quant"]
    quant_act_dtype: DTypeCode
    scale_dtype: Slot[DTypeCode]
    weight_layout: TensorLayout
    linear_method: ContractLinearMethod
    is_mx: bool
    weight_block: tuple[int, int] | tuple[()] = ()
    activation_group_size: int = 0
    weight_scale_bytes: float = 0.0
    int8_weight_metadata: Literal["", "scale_only", "scale_offset"] = ""
    weight_scale_dtype: Slot[DTypeCode] = EMPTY_SLOT


def plan_from_token(token: str, *, act_dtype: DTypeCode, arch_family: str) -> LinearQuantPlan:
    key = token.strip().lower().replace("-", "_")
    if key in {"mxfp8", "mx_fp8", "w8a8_mxfp8", "w8a8_mxfp"}:
        return LinearQuantPlan("mxfp8", DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8", True, (1, 32), 32, 1.0)
    if key in {"w4a4_mxfp4"}:
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP4_E2M1, Slot.of(DTypeCode.FP8_E8M0), "ND", "mx_fp4", True, (1, 32), 32, 1.0)
    if key in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4", "w4a8_mxfp4", "w4a8_mxfp"}:
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp4", True, (1, 32), 32, 1.0)
    if key in {"w4a4", "w4a4_laos"}:
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT4, Slot.of(DTypeCode.FP32), "NZ", "w4a4_laos", False, (), 0, 4.0)
    if key in {"w4a8", "w4a8_dynamic", "int4"}:
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w4a8", False, (1, 128), 0, 4.0)
    if key == "w8a8_static":
        return LinearQuantPlan("int8", DTypeCode.INT8, "static_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, 4.0, "scale_offset")
    if key in {"w8a8", "w8a8_dynamic", "int8"}:
        return LinearQuantPlan("int8", DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, 4.0, "scale_offset")
    if key in {"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic", "hf_fp8_block"} and arch_family == "A5":
        return LinearQuantPlan("fp8_e4m3", DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), "NZ", "fp8", False, (128, 128), 128, 4.0)
    if key in {"fp16", "float16"}:
        return LinearQuantPlan("fp16", DTypeCode.FP16, "none", DTypeCode.FP16, EMPTY_SLOT, "ND", "dense", False)
    return LinearQuantPlan(act_dtype.value, act_dtype, "none", act_dtype, EMPTY_SLOT, "ND", "dense", False)


def _effective_weight_block(cat_q: QuantSpec, category: str) -> tuple[int, int] | tuple[()]:
    if category == "routed_expert" and cat_q.expert_block > 1:
        return (1, cat_q.expert_block)
    wb = cat_q.weight_block
    return (wb[0], wb[1]) if (len(wb) == 2 and wb not in {(0, 0), (1, 1)}) else ()


def _plan_from_qspec(
    qspec: QuantSpec, plan: LayerPlan,
    category: FfnQuantCategory,
    *, act_dtype: DTypeCode, arch_family: str, static_act: bool = False,
) -> LinearQuantPlan:
    layer_q = projection_quant(qspec, plan)
    excl = frozenset(layer_q.exclusions)
    eff_cat = "dense_mlp" if category == "mlp" else category
    parent_cat = eff_cat.split(".", 1)[0]
    if parent_cat == "dense_mlp" and (excl & {"dense_mlp", "mlp", "dense", "ffn"}):
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)
    if eff_cat in excl or parent_cat in excl:
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)
    cat_q = layer_q.for_category(eff_cat)
    w_fmt = layer_q.format_for(eff_cat).strip().lower()
    if w_fmt in _FLOAT_QUANT_FORMATS:
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)
    a_fmt = cat_q.activation_format.strip().lower()
    s_fmt = cat_q.execution_weight_scale_format().strip().lower()
    is_e8m0 = s_fmt in {"e8m0", "fp8_e8m0", "ue8m0"}
    wb = _effective_weight_block(cat_q, parent_cat)
    if w_fmt in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4"}:
        if arch_family != "A5":
            return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)
        a_dt = DTypeCode.FP4_E2M1 if a_fmt in {"fp4_e2m1", "mxfp4", "mx_fp4", "fp4"} else DTypeCode.FP8_E4M3
        w_lay: TensorLayout = "ND" if a_dt == DTypeCode.FP4_E2M1 else "NZ"
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", a_dt, Slot.of(DTypeCode.FP8_E8M0), w_lay, "mx_fp4", True, wb or (1, 32), 32, 1.0)
    if w_fmt in {"mxfp8", "mx_fp8"} or (w_fmt in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} and is_e8m0):
        if arch_family == "A5":
            return LinearQuantPlan("mxfp8", DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8", True, wb or (1, 32), 32, 1.0)
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)
    if w_fmt in {"int4", "w4a8", "w4a8_dynamic"}:
        if a_fmt in {"int4", "w4a4", "w4a4_laos"}:
            return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT4, Slot.of(DTypeCode.FP32), "NZ", "w4a4_laos", False, (), 0, 4.0)
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w4a8", False, wb, 0, 4.0)
    if w_fmt in {"int8", "w8a8", "w8a8_dynamic", "w8a8_static"}:
        is_static = static_act or w_fmt == "w8a8_static" or layer_q.name.strip().lower() == "w8a8_static"
        meta_raw = cat_q.execution_int8_weight_metadata()
        meta: Literal["", "scale_only", "scale_offset"] = "scale_only" if meta_raw == "scale_only" else "scale_offset"
        sc_b = float(cat_q.execution_weight_scale_bytes() or 4.0)
        w_sc_dt: Slot[DTypeCode] = (
            Slot.of(DTypeCode.BF16)
            if arch_family in {"A3", "A5"} and s_fmt in {"bf16", "bfloat16"}
            else EMPTY_SLOT
        )
        return LinearQuantPlan(
            "int8", DTypeCode.INT8, "static_quant" if is_static else "dynamic_quant", DTypeCode.INT8,
            Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, sc_b, meta, w_sc_dt,
        )
    if w_fmt in {"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic"} and arch_family == "A5":
        return LinearQuantPlan("fp8_e4m3", DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), "NZ", "fp8", False, wb or (128, 128), cat_q.activation_group_size or 128, 4.0)
    if w_fmt not in {"", "none", "auto", "bf16", "bfloat16"}:
        return plan_from_token(w_fmt, act_dtype=act_dtype, arch_family=arch_family)
    return plan_from_token(act_dtype.value, act_dtype=act_dtype, arch_family=arch_family)


def _curated_matches_explicit_quant(qmap: CheckpointQuantMap, raw_q_str: str, *, declared_preset: str) -> bool:
    mqt = qmap.model_quant_type.strip().lower()
    tags = frozenset(r.raw_tag.strip().lower() for r in qmap.rules if r.raw_tag.strip().lower() not in {"", "float"})
    if not tags:
        return False
    if raw_q_str in {"w8a8", "w8a8_dynamic"}:
        return mqt == "w8a8_dynamic" and tags <= {"w8a8_dynamic"}
    if raw_q_str in {"w8a8_mxfp8", "mxfp8"}:
        return mqt == "w8a8_mxfp8" and tags <= {"w8a8_mxfp8"}
    if raw_q_str in {"w4a4_mxfp4", "mxfp4"}:
        return mqt == "w4a4_mxfp4" and "w4a4_mxfp4" in tags and tags <= {"w4a4_mxfp4", "w8a8_mxfp8"}
    if raw_q_str in {"w4a8_dynamic", "w4a8"}:
        return (
            "w4a8_dynamic" in tags
            and not (tags & {"w4a8_mxfp", "w8a8_mxfp8", "w4a4_mxfp4"})
            and (
                mqt in {"w4a8_dynamic", "w4a8"}
                or declared_preset in {"w4a8_dynamic", "w4a8"}
                or "w4a8" in qmap.provenance.checkpoint_id.lower()
            )
        )
    if raw_q_str == "w4a8_mxfp":
        return (mqt == "w4a8_mxfp" or declared_preset == "w4a8_mxfp") and any("mxfp" in t or "w4a8" in t for t in tags)
    return False


def _match_curated_quant_spec(model_name: str, raw_q_str: str, *, hw_family: str) -> Slot[QuantSpec]:
    canon_low, raw_low, hw_low = model_name.strip().lower(), raw_q_str.strip().lower(), hw_family.strip().lower()
    if not canon_low or raw_low not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [r for r in rows if r[0] == hw_low] + [r for r in rows if r[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        cands: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            alt_repo = opts.get(key)
            if isinstance(alt_repo, str) and alt_repo:
                cands.append((alt_repo, ""))
        raw_alts = opts.get("alternatives")
        if isinstance(raw_alts, (list, tuple)):
            for alt_repo in raw_alts:
                if isinstance(alt_repo, str) and alt_repo:
                    cands.append((alt_repo, ""))
        for cand_repo, decl_preset in cands:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            qmap = lookup_curated_checkpoint(cand_repo)
            if qmap.present and _curated_matches_explicit_quant(qmap.value, raw_low, declared_preset=decl_preset):
                return Slot.of(quant_spec_from_checkpoint_map(qmap.value))
    return EMPTY_SLOT


def resolve_linear_quant_plan(
    rctx: ReplicaBuildContext, plan: LayerPlan,
    category: FfnQuantCategory,
) -> LinearQuantPlan:
    arch = rctx.scenario.hardware.arch_family
    eff_cat: FfnQuantCategory = "dense_mlp" if category == "mlp" else category
    parent_cat = eff_cat.split(".", 1)[0]
    tl = rctx.bundle.case.runtime.tensor_layouts
    static_act = tl.get(f"static_act_quant.{eff_cat}") == "static_per_tensor" or (
        tl.get(f"static_act_quant.{parent_cat}") == "static_per_tensor"
    ) or (
        parent_cat == "dense_mlp" and tl.get("static_act_quant.mlp") == "static_per_tensor"
    )
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    explicit_opt = is_set(rctx.scenario.spec.opt.quant)
    opt_qspec = rctx.scenario.spec.opt.quant_spec
    explicit_qspec = is_set(opt_qspec)
    if is_set(opt_qspec):
        return _plan_from_qspec(opt_qspec, plan, eff_cat, act_dtype=rctx.act_dtype, arch_family=arch, static_act=static_act)
    if explicit_opt and opt_method in _FLOAT_QUANT_FORMATS and not explicit_qspec:
        return plan_from_token(opt_method, act_dtype=rctx.act_dtype, arch_family=arch)
    if rctx.model.quant.present and any(k == "checkpoint" for k, _ in rctx.model.quant.value.source):
        return _plan_from_qspec(rctx.model.quant.value, plan, eff_cat, act_dtype=rctx.act_dtype, arch_family=arch, static_act=static_act)
    if explicit_opt and opt_method not in {"", "none", "auto"}:
        curated = _match_curated_quant_spec(rctx.model.name, opt_method, hw_family=arch)
        if curated.present:
            return _plan_from_qspec(curated.value, plan, eff_cat, act_dtype=rctx.act_dtype, arch_family=arch, static_act=static_act)
    if rctx.model.quant.present:
        return _plan_from_qspec(rctx.model.quant.value, plan, eff_cat, act_dtype=rctx.act_dtype, arch_family=arch, static_act=static_act)
    if explicit_opt and opt_method not in {"", "none", "auto"}:
        rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
        if rec.found:
            return _plan_from_qspec(rec.value.spec, plan, eff_cat, act_dtype=rctx.act_dtype, arch_family=arch, static_act=static_act)
        return plan_from_token(opt_method, act_dtype=rctx.act_dtype, arch_family=arch)
    return plan_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, arch_family=arch)


def scale_slot(qplan: LinearQuantPlan) -> Slot[ScaleFormat]:
    return Slot.of(qplan.scale_dtype.value) if qplan.scale_dtype.present else EMPTY_SLOT


def build_matrix_quant_contract(
    qplan: LinearQuantPlan, output_dtype: DTypeCode, *, m: int = 0, n: int = 0, k: int = 0, groups: int = 1,
) -> OpQuantContract:
    s_fmt = scale_slot(qplan)
    w_s_fmt: Slot[ScaleFormat] = (
        Slot.of(qplan.weight_scale_dtype.value)
        if groups == 1 and qplan.weight_scale_dtype.present else s_fmt
    )
    act_s_fmt: Slot[ScaleFormat] = EMPTY_SLOT if qplan.act_quant_kind == "static_quant" else s_fmt
    sig = f"{qplan.linear_method}:{qplan.quant_act_dtype.value}x{qplan.weight_dtype.value}->{output_dtype.value}"
    wb: Slot[tuple[int, int]] = (
        Slot.of((qplan.weight_block[0], qplan.weight_block[1]))
        if len(qplan.weight_block) == 2 and qplan.weight_block not in {(0, 0), (1, 1)}
        else EMPTY_SLOT
    )
    ag = Slot.of(qplan.activation_group_size) if qplan.activation_group_size > 0 else EMPTY_SLOT
    wsb = Slot.of(qplan.weight_scale_bytes) if qplan.weight_scale_bytes > 0.0 else EMPTY_SLOT
    meta = Slot.of(qplan.int8_weight_metadata) if qplan.int8_weight_metadata else EMPTY_SLOT
    act_sc_sh: Slot[tuple[int, ...]] = EMPTY_SLOT
    act_sc_b: Slot[float] = EMPTY_SLOT
    if qplan.act_quant_kind == "dynamic_quant" and m > 0:
        if qplan.activation_group_size == 0:
            act_sc_sh = Slot.of((m,))
            act_sc_b = Slot.of(float(m * 4))
        elif k > 0:
            n_grp = math.ceil(k / qplan.activation_group_size)
            act_sc_sh = Slot.of((m, n_grp))
            act_sc_b = Slot.of(float(m * n_grp * 4))
    epi: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    packed: Slot[int] = EMPTY_SLOT
    if (
        groups == 1 and qplan.linear_method == "w8a8" and m > 0 and n > 0 and k > 0
        and output_dtype in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}
    ):
        meta_cols = 1 if qplan.int8_weight_metadata == "scale_only" else 2
        col_bytes = float(n * meta_cols) * (qplan.weight_scale_bytes or 4.0)
        row_bytes = float(m * 4) if qplan.act_quant_kind != "static_quant" else 0.0
        epi = Slot.of(MatrixEpilogueContract(row_bytes, col_bytes, 4.0))
        packed = Slot.of(n * k + round(col_bytes))
    return OpQuantContract(
        weight_dtype=Slot.of(qplan.weight_dtype), weight_format=Slot.of(qplan.weight_dtype),
        input_format=Slot.of(qplan.quant_act_dtype), output_format=Slot.of(output_dtype),
        activation_format=Slot.of(qplan.quant_act_dtype),
        compute_dtype=Slot.of(qplan.quant_act_dtype), compute_format=Slot.of(qplan.quant_act_dtype),
        scale_format=s_fmt, weight_scale_format=w_s_fmt, activation_scale_format=act_s_fmt,
        activation_scale_shape=act_sc_sh, activation_scale_bytes=act_sc_b,
        weight_scale_bytes=wsb, int8_weight_metadata=meta,
        activation_group_size=ag, weight_block=wb,
        weight_layout=Slot.of(qplan.weight_layout), linear_method=Slot.of(qplan.linear_method),
        precision_abi_signature=Slot.of(sig), matrix_epilogue=epi, packed_weight_bytes=packed,
    )


def resolve_router_dtypes(plan: LayerPlan, model: ModelSpec, act_dtype: DTypeCode) -> tuple[DTypeCode | None, DTypeCode]:
    """Return ``(router_input_cast_dtype_or_None, router_output_dtype)`` from structural traits."""
    fp32_gate = False
    for fact_key, fact_val in reversed(model.catalog_facts):
        if fact_key == "need_fp32_gate":
            if fact_val is False:
                out_dt = parse_dtype_code(plan.router_output_dtype) if plan.router_output_dtype else act_dtype
                return None, out_dt
            fp32_gate = fact_val is True
            break
    if fp32_gate or (plan.attention == "gqa" and plan.router_noaux_tc):
        return DTypeCode.FP32, DTypeCode.FP32
    eff_in = plan.router_dtype.strip().lower()
    in_dt = parse_dtype_code(eff_in) if eff_in in {"bf16", "fp16"} else None
    if in_dt == act_dtype:
        in_dt = None
    out_dt = parse_dtype_code(plan.router_output_dtype) if plan.router_output_dtype else DTypeCode.FP32
    return in_dt, out_dt


def is_raw_eager_runtime(rctx: ReplicaBuildContext) -> bool:
    """True when the scenario or runtime stack executes in raw-eager or eager feature track."""
    rt = rctx.bundle.case.runtime
    sc = rt.stack_context
    policy = rt.execution_overrides.execution_policy
    return (
        rctx.scenario.spec.env.stack in {"raw_eager", "raw-eager"}
        or sc.raw_eager
        or sc.stack_id in {"", "raw_eager", "raw-eager"}
        or sc.feature_track == "eager"
        or sc.stack_track.strip().lower() == "raw_eager"
        or (policy.present and policy.value.raw_eager.value_or(False))
    )


def _effective_torch_compile(rctx: ReplicaBuildContext) -> bool:
    """Resolve effective ``torch.compile`` state honoring model ``supports_torch_compile`` facts."""
    rt = rctx.bundle.case.runtime
    if is_raw_eager_runtime(rctx) or not rt.enable_torch_compile:
        return False
    if is_set(rctx.scenario.spec.opt.torch_compile):
        return bool(rctx.scenario.spec.opt.torch_compile)
    raw_track = rctx.scenario.spec.opt.feature_track
    track = (
        raw_track.strip().lower()
        if is_set(raw_track)
        else rt.stack_context.stack_track.strip().lower()
    )
    if track in {"proposed", "target"}:
        return True
    for key, val in rctx.model.catalog_facts:
        if key == "supports_torch_compile":
            return bool(val)
    return True


def uses_moe_muls_add(rctx: ReplicaBuildContext, plan: LayerPlan) -> bool:
    """True when compiled shared+routed residual join lowers to fused ``muls_add_kernel``."""
    rt = rctx.bundle.case.runtime
    return (
        _effective_torch_compile(rctx)
        and not plan.shared_expert_gate
        and not plan.hyper_connections
        and plan.hc_lowrank <= 0
        and plan.hc_final_collapse == "learned"
        and float(plan.routed_scaling_factor) != 1.0
        and rt.execution_overrides.fuse_muls_add.value_or(True)
    )


@dataclass(frozen=True, slots=True)
class EplbSlotGeometry:
    """Resolved per-rank physical expert slot geometry including EPLB redundancy."""

    logical_experts: int
    physical_experts: int
    local_base_experts: int
    local_redundant_experts: int
    local_physical_experts: int
    total_redundant_slots: int
    local_expert_ids: tuple[int, ...]
    expert_range_start: int
    expert_range_end: int
    force_eplb_active: bool


@dataclass(frozen=True, slots=True)
class MoeTransportDecision:
    """Policy-driven MoE transport mode bound strictly to ``ResolvedStep``."""

    mode: MoeTransportMode
    effective_fused_mc2: int
    fuse_shared_expert: bool
    mc2_dispatch_native: str
    mc2_combine_native: str
    comm_mode_tag: str
    prefill_mc2_active: bool
    use_v2_local_routing: bool


@dataclass(frozen=True, slots=True)
class MoeDispatchArtifacts:
    """SSA tensors and patch metadata emitted by MoE dispatch/transport stage."""

    decision: MoeTransportDecision
    eplb: EplbSlotGeometry
    expert_in: TensorValue
    group_rows: tuple[int, ...]
    ep_routing: Slot[RoutingRealizationContract]
    local_inverse_idx: TensorValue | None
    gathered_weights: TensorValue | None
    local_pack_spec: MoeRoutingKernelSpec | None
    dispatch_op_id: str
    allgather_op_ids: tuple[str, ...]
    fused_output: TensorValue | None
    megamoe_geometry: Slot[FusedExpertTransportGeometry]
    megamoe_level: int
    partition: MoeEpTokenPartition
    expected_active_experts: Slot[float] = EMPTY_SLOT
    mc2_bundle: Mc2StagedSpecBundle | None = None
    mc2_meta_ports: tuple[tuple[PortName, TensorValue], ...] = ()
    dispatch_quantized: bool = False
    dispatch_scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dispatch_scale_shape: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = ()
    dispatch_scale_bytes: int = 0
    dispatch_scale_group: int = 0
    dispatch_scale: TensorValue | None = None
    reorder_op_id: str = ""
    reorder_inv_map: TensorValue | None = None
    allgather_axis: Literal["ep", "dp"] = "ep"
    allgather_group: int = 1
    allgather_sp_active: bool = False
    allgather_quant_plan: LinearQuantPlan | None = None


def balanced_expert_rows(routed_tokens: int, local_slots: int) -> tuple[int, ...]:
    """Partition ``routed_tokens`` evenly across ``local_slots`` local expert slots."""
    slots = max(1, local_slots)
    base, rem = divmod(max(0, routed_tokens), slots)
    return tuple(base + (1 if idx < rem else 0) for idx in range(slots))


def _schema_parallel(p: SolvedParallelTopology) -> SchemaParallelSpec:
    ep = max(1, p.ep)
    return SchemaParallelSpec(
        tp=p.tp, dp=p.dp, ep=ep, pp=p.pp, pcp=p.pcp, dcp=p.dcp,
        expert_tp=Slot.of(p.etp) if ep > 1 else EMPTY_SLOT,
        redundant_experts_per_rank=p.redundant_experts_per_rank,
    )


def resolve_eplb_slot_geometry(
    plan: LayerPlan, parallel: SolvedParallelTopology, replica: int, *, force_eplb_mode: str,
) -> EplbSlotGeometry:
    """Resolve physical local expert slots via canonical ``expert_slot_plan``."""
    num_experts, ep = plan.num_experts, max(1, parallel.ep)
    slot_plan = expert_slot_plan(plan, _schema_parallel(parallel))
    ep_rank = replica % ep
    l_base, l_red = slot_plan.base_slots_by_rank[ep_rank], slot_plan.redundant_slots_by_rank[ep_rank]
    t_base, t_red = sum(slot_plan.base_slots_by_rank), sum(slot_plan.redundant_slots_by_rank)
    base_ids, _ = slot_plan.split_expert_ids(ep_rank)
    return EplbSlotGeometry(
        num_experts, t_base + t_red, l_base, l_red, l_base + l_red, t_red,
        slot_plan.expert_ids_by_rank[ep_rank], min(base_ids) if base_ids else 0,
        (max(base_ids) + 1) if base_ids else num_experts, force_eplb_mode != "off",
    )


def build_ep_routing_realization(
    *, stage: int, layer_idx: int, role: str, ep: int, eplb: EplbSlotGeometry,
    top_k: int, tokens: int, group_rows: tuple[int, ...], verify_width: int,
) -> RoutingRealizationContract:
    """Build exact conserved ``RoutingRealizationContract`` for balanced or EPLB EP."""
    return _build_ep_routing_impl(
        stage=stage, layer_idx=layer_idx, role=role, ep=ep, logical_experts=eplb.logical_experts,
        physical_experts=eplb.physical_experts, total_redundant_slots=eplb.total_redundant_slots,
        force_eplb_active=eplb.force_eplb_active, top_k=top_k, tokens=tokens, group_rows=group_rows, verify_width=verify_width,
    )


def _megamoe_geometry_supported(model: ModelSpec, ep: int) -> bool:
    return (
        1 < ep <= _MEGAMOE_MAX_EP
        and model.num_experts > 0 and model.num_experts % ep == 0
        and 1 <= model.top_k <= _MEGAMOE_TOP_K_LIMIT
        and model.moe_intermediate_size > 0
        and model.hidden_size % _MEGAMOE_WIDTH_ALIGN == 0
        and model.moe_intermediate_size % _MEGAMOE_WIDTH_ALIGN == 0
    )


def _installed_providers(ctx: LayerBuildContext) -> frozenset[str]:
    env_slot = ctx.replica_ctx.bundle.case.runtime.environment
    return frozenset(env_slot.value.installed_providers) if env_slot.present else frozenset()


def resolve_moe_transport_decision(
    ctx: LayerBuildContext, eplb: EplbSlotGeometry, *,
    routed_weight_tag: str, routed_is_mx: bool, has_shared: bool,
    shared_qplan: LinearQuantPlan | None = None, has_latent: bool = False,
    shared_inter_matches: bool = True,
) -> MoeTransportDecision:
    """Resolve effective MoE transport mode strictly from resolved policy & phase."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    par, mc = rctx.scenario.parallel, rctx.scenario.moe_comm
    arch, ep = rctx.scenario.hardware.arch_family, par.ep
    is_a5, use_v2 = arch == "A5", arch == "A2"
    mc2_disp = "MoeDistributeDispatchV3" if is_a5 else "MoeDistributeDispatchV2"
    mc2_comb = "MoeDistributeCombineV3" if is_a5 else "MoeDistributeCombineV2"

    def _make(
        mode: MoeTransportMode, *, fused: int = 0, fuse_shared: bool = False,
        tag: str | None = None, prefill_mc2: bool = False,
    ) -> MoeTransportDecision:
        return MoeTransportDecision(
            mode=mode, effective_fused_mc2=fused, fuse_shared_expert=fuse_shared,
            mc2_dispatch_native=mc2_disp, mc2_combine_native=mc2_comb,
            comm_mode_tag=mode if tag is None else tag,
            prefill_mc2_active=prefill_mc2, use_v2_local_routing=use_v2,
        )

    if ep <= 1:
        return _make("local")
    rt = rctx.bundle.case.runtime
    sh = rt.sharding_overrides
    is_prefill = rctx.step.phase == "prefill"
    prefill_mc2_active = is_prefill and mc.prefill_mc2
    phase_mc2 = mc.effective_fused_mc2 if ((not is_prefill) or mc.prefill_mc2) else 0
    explicit_fused_mc2 = mc.requested_fused_mc2 > 0
    raw_opt_comm = rctx.scenario.spec.opt.moe_comm_mode
    explicit_comm = raw_opt_comm if is_set(raw_opt_comm) else "auto"
    is_raw_eager = is_raw_eager_runtime(rctx)
    force_eplb_src = rt.kernels.get("force_eplb_source")
    force_eplb_ag = (
        isinstance(force_eplb_src, Mapping)
        and force_eplb_src.get("kind") == "ascend_allgather_force_eplb"
    )
    runtime_ag = rt.moe_recipe == "allgather" or sh.moe_comm_mode == "allgather" or force_eplb_ag
    dyn_disabled = sh.moe_dynamic_comm_enabled.present and not sh.moe_dynamic_comm_enabled.value
    if mc.moe_comm_mode == "allgather" or explicit_comm == "allgather" or runtime_ag:
        return _make("allgather")
    if mc.moe_comm_mode == "alltoallv" or explicit_comm == "alltoallv":
        return _make("alltoallv")
    if mc.moe_comm_mode == "ep_alltoall" or explicit_comm == "ep_alltoall":
        return _make("ep_alltoall")
    if explicit_comm == "alltoall" or (is_prefill and not mc.prefill_mc2) or is_raw_eager:
        return _make("alltoall")

    providers = _installed_providers(ctx)
    act_kind = plan.ffn_activation.strip().lower()
    allowed_w = _MEGAMOE_A5_WEIGHTS if is_a5 else _MEGAMOE_A3_WEIGHTS
    ckpt_ok = True
    if not is_a5 and rctx.model.quant.present:
        ckpt_w = apply_layer_quant_override(rctx.model.quant.value, plan).format_for("routed_expert").strip().lower()
        ckpt_ok = ckpt_w not in _MEGAMOE_A5_MX_WEIGHTS
    std_clamped = (
        act_kind in {"swiglu", "silu", "swiglu_clamped"}
        and plan.swiglu_alpha == 1.0
        and plan.swiglu_beta == 0.0
    )
    is_bf16_a3 = arch == "A3" and routed_weight_tag == "bf16"
    act_ok = (
        (act_kind in {"swiglu", "silu"} and plan.swiglu_limit <= 0.0)
        if is_bf16_a3
        else (
            (act_kind in _MEGAMOE_ALLOWED_ACTS and plan.swiglu_limit <= 0.0)
            or std_clamped
            or (is_a5 and routed_is_mx and act_kind == "swigluoai")
        )
    )
    fused_base_ok = (
        arch in {"A3", "A5"} and par.etp == 1
        and (not eplb.force_eplb_active or rctx.active_tokens * par.dp >= ep)
        and _megamoe_geometry_supported(rctx.model, ep)
        and routed_weight_tag in allowed_w and ckpt_ok and act_ok
    )
    dynamic_mc2_mode = (
        sh.moe_comm_mode.strip().lower() == "dynamic"
        or (is_set(raw_opt_comm) and raw_opt_comm == "auto")
    )
    a3_dispatch_ffn_ok = (
        arch == "A3" and explicit_fused_mc2 and phase_mc2 == 1 and fused_base_ok
        and rctx.scenario.capture.torch_compile and ep <= 32
        and (is_bf16_a3 or dynamic_mc2_mode or "cann_ops_transformer" not in providers)
    )
    if a3_dispatch_ffn_ok:
        return _make("megamoe", fused=1, fuse_shared=False, prefill_mc2=prefill_mc2_active)
    mega_ok = fused_base_ok and "cann_ops_transformer" in providers
    if explicit_fused_mc2 and phase_mc2 >= 2 and mega_ok:
        if is_bf16_a3:
            return _make("megamoe", fused=1, fuse_shared=False, prefill_mc2=prefill_mc2_active)
        level3_q_ok = (is_a5 and routed_is_mx) or (arch == "A3" and routed_weight_tag == "int8")
        shared_q_ok = (
            True if shared_qplan is None
            else (
                (is_a5 and shared_qplan.is_mx and shared_qplan.tag == routed_weight_tag)
                or (arch == "A3" and shared_qplan.weight_dtype == DTypeCode.INT8 and shared_qplan.act_quant_kind != "none")
            )
        )
        can_fuse_shared = (
            phase_mc2 == 3 and mc.megamoe_shared_expert_fusion and level3_q_ok and shared_q_ok
            and has_shared and not has_latent and shared_inter_matches
            and not plan.shared_expert_gate and (par.shared_expert_dp or par.tp == 1)
        )
        return _make("megamoe", fused=3 if can_fuse_shared else 2, fuse_shared=can_fuse_shared, prefill_mc2=prefill_mc2_active)
    if explicit_comm == "mc2" or mc.moe_comm_mode == "mc2" or phase_mc2 > 0:
        return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
    if dyn_disabled:
        return _make("alltoall")
    mc2_cap = _MC2_TOKENS_PER_RANK_LIMIT * par.tp
    top_k = plan.top_k or rctx.model.top_k or 1
    if arch == "A5":
        if rctx.active_tokens <= mc2_cap:
            return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
        return _make("allgather" if ep <= top_k else "alltoall")
    if arch == "A3":
        if rctx.active_tokens <= mc2_cap:
            return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
        return _make("alltoall")
    if arch == "A2" and par.dp > 1:
        return _make("allgather")
    if arch == "A2" and eplb.local_physical_experts <= _A2_MC2_MAX_EXPERTS_PER_RANK and ep >= _A2_MC2_MIN_WORLD_SIZE and rctx.active_tokens <= mc2_cap:
        return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
    return _make("alltoall")


def _emit_local_permute(
    builder: LogicalGraphBuilder,
    x: TensorValue,
    routing_ids: TensorValue,
    *,
    tokens: int, hidden: int, routed_rows: int, eplb: EplbSlotGeometry,
    top_k: int, act_dtype: DTypeCode, use_v2: bool, name: str,
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue, MoeRoutingKernelSpec]:
    native_sym = (
        f"{cann_symbols.CANN_CALL_NAMESPACE}MoeInitRoutingV2" if use_v2 else cann_symbols.MoeInitRoutingV3
    )
    variant: Literal["moe_init_routing_v2", "moe_init_routing_v3"] = (
        "moe_init_routing_v2" if use_v2 else "moe_init_routing_v3"
    )
    pack_spec = MoeRoutingKernelSpec(
        variant=variant, tokens=tokens, hidden_size=hidden,
        num_experts=eplb.logical_experts, top_k=top_k,
        expert_range_start=eplb.expert_range_start, expert_range_end=eplb.expert_range_end,
        expert_tokens_num_type="count", dtype=act_dtype, output_dtype=act_dtype,
    )
    pack_call = NativeCallDeclaration(
        native_kinds=(native_sym,),
        outputs=(
            TensorGeometry(PortName("output"), Slot.of(act_dtype), Slot.of((routed_rows, hidden))),
            TensorGeometry(PortName("inverse_indices"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))),
            TensorGeometry(PortName("expert_tokens_count"), Slot.of(DTypeCode.INT64), Slot.of((eplb.local_physical_experts,))),
        ),
    )
    outs = builder.native_vector(
        ((PortName("x"), x), (PortName("expert_idx"), routing_ids)),
        family=make_op_family("routing"), native_call=Slot.of(pack_call),
        name=name, capture=capture,
    )
    return outs[0], outs[1], pack_spec


def emit_moe_dispatch(
    ctx: LayerBuildContext,
    builder: LogicalGraphBuilder,
    normed: TensorValue,
    routing_ids: TensorValue,
    routing_weights: TensorValue,
    *,
    decision: MoeTransportDecision,
    eplb: EplbSlotGeometry,
    local_expert_inter: int,
    local_shared_inter: int,
    top_k: int,
    dispatch_dtype: DTypeCode,
    capture: Slot[PhysicalCaptureDeclaration],
    latent_width: int | None = None,
    routed_qplan: LinearQuantPlan | None = None,
    allgather_op_ids: tuple[str, ...] = (),
) -> MoeDispatchArtifacts:
    """[Cohesive-Pipeline] Emit MoE dispatch (or fused MegaMoE) SSA nodes for the resolved transport mode."""
    rctx = ctx.replica_ctx
    par = rctx.scenario.parallel
    ep = par.ep
    active_tokens = rctx.active_tokens
    tokens = active_tokens if decision.mode == "allgather" else normed.layout.shape[0]
    hidden = latent_width if latent_width is not None else rctx.model.hidden_size
    dp_tokens = sum(rctx.q_lens) if (par.tp > 1 and rctx.q_lens and sum(rctx.q_lens) > active_tokens) else active_tokens
    cap_padded, _ = select_capture_bucket(rctx.scenario.capture, rctx.step.phase, dp_tokens)
    raw_views = rctx.bundle.request_views
    if (
        raw_views
        and rctx.role != "draft"
        and any(v.draft_proposal_tokens > 0 for views in raw_views.values() for v in views)
        and (rctx.replica not in raw_views or sum(v.q_len for v in raw_views[rctx.replica]) < dp_tokens)
    ):
            raw_views = {
                rep: tuple(replace(v, q_len=v.verify_query_len) if v.draft_proposal_tokens > 0 else v for v in views)
                for rep, views in raw_views.items()
            }
    partition = resolve_ep_token_partition(
        ep=ep, dp=par.dp, tp=par.tp, replica=rctx.replica,
        active_tokens=dp_tokens, capture_padded_tokens=cap_padded, views_by_replica=raw_views,
    )
    load = resolve_ep_load_estimate(
        model=rctx.model, plan=ctx.plan, schema_parallel=_schema_parallel(par), partition=partition,
        top_k=top_k, ep=ep, force_eplb_active=eplb.force_eplb_active,
        total_redundant_slots=eplb.total_redundant_slots,
        probabilistic_allowed=decision.mode in {"mc2_staged", "megamoe", "alltoall", "allgather"},
    )
    ag_sp = decision.mode == "allgather" and par.tp > 1 and par.sp
    ag_group = (ep if ag_sp else max(1, par.dp)) if decision.mode == "allgather" else 1
    ag_axis: Literal["ep", "dp"] = "ep" if ag_sp else "dp"
    ag_tokens = tokens * ag_group if decision.mode == "allgather" else tokens
    routed_rows = (
        max(1, (ag_tokens * top_k) // max(1, ep)) if decision.mode == "allgather"
        else (max(1, partition.local_allocated_tokens * top_k) if decision.mode == "alltoall" else load.received_rows)
    )
    if decision.mode in {"megamoe", "alltoall", "allgather"} and load.is_probabilistic:
        active_slots = max(1, min(eplb.local_physical_experts, math.ceil(load.expected_active_experts)))
        group_rows = balanced_expert_rows(routed_rows, active_slots) + (0,) * (eplb.local_physical_experts - active_slots)
    else:
        group_rows = () if load.is_probabilistic else balanced_expert_rows(routed_rows, eplb.local_physical_experts)
    exp_act = Slot.of(load.expected_active_experts) if load.is_probabilistic and decision.mode == "mc2_staged" else EMPTY_SLOT
    ep_routing: Slot[RoutingRealizationContract] = (
        Slot.of(build_ep_routing_realization(
            stage=ctx.stage, layer_idx=ctx.layer_idx, role=rctx.role, ep=ep, eplb=eplb, top_k=top_k,
            tokens=partition.local_allocated_tokens, group_rows=group_rows, verify_width=rctx.step.verify_width,
        ))
        if ep > 1 and (decision.mode in {"megamoe", "alltoall", "allgather"} or not load.is_probabilistic) else EMPTY_SLOT
    )
    disp_op_id = f"{ctx.prefix}.unpack" if decision.mode == "megamoe" else f"{ctx.prefix}.dispatch"
    is_a5 = rctx.scenario.hardware.arch_family == "A5"
    if routed_qplan is not None and routed_qplan.is_mx:
        scale_row_b = hidden // 32
    elif routed_qplan is not None and routed_qplan.act_quant_kind == "dynamic_quant":
        n_sc_grp = math.ceil(hidden / routed_qplan.activation_group_size) if routed_qplan.activation_group_size > 0 else 1
        scale_row_b = n_sc_grp * 4
    else:
        scale_row_b = 0
    quant_disp_dt = routed_qplan.quant_act_dtype if routed_qplan is not None else rctx.act_dtype
    disp_row_b = round(hidden * dtype_bytes(quant_disp_dt.value)) + scale_row_b
    comb_row_b = round(hidden * dtype_bytes(rctx.act_dtype.value))

    if decision.mode == "megamoe":
        link_rows = max(1, partition.local_allocated_tokens * top_k)
        disp_remote = float(link_rows * disp_row_b) * float(ep - 1) / float(ep)
        comb_remote = float(link_rows * comb_row_b) * float(ep - 1) / float(ep)
        mega_routing = (
            Slot.of(replace(ep_routing.value, ordered_routes=(), uniform_source_assignments=()))
            if (load.is_probabilistic and ep_routing.present)
            else ep_routing
        )
        base_geo = MoeTransportGeometry(
            kind=Slot.of("fused_dispatch_ffn_combine"), role=Slot.of("mc2"),
            ep_rank=Slot.of(rctx.replica % ep), world_size=Slot.of(ep),
            logical_rows=Slot.of(tokens), physical_rows=Slot.of(tokens),
            width=Slot.of(hidden), top_k=Slot.of(top_k), row_bytes=Slot.of(disp_row_b),
            effective_enable_fused_mc2=Slot.of(decision.effective_fused_mc2),
        )
        is_a3_w4a8_msd = (
            rctx.scenario.hardware.arch_family == "A3"
            and routed_qplan is not None
            and routed_qplan.quant_act_dtype == DTypeCode.INT8
            and routed_qplan.weight_dtype == DTypeCode.INT4
        )
        fused_geo = FusedExpertTransportGeometry(
            base=base_geo, intermediate=local_expert_inter,
            shared_intermediate=local_shared_inter if decision.fuse_shared_expert else 0,
            routed_rows=float(routed_rows), dispatch_link_bytes=disp_remote, combine_link_bytes=comb_remote,
            gmm1_msd_w4a8=is_a3_w4a8_msd, gmm2_msd_w4a8=is_a3_w4a8_msd,
        )
        mega_spec = MoeDispatchKernelSpec(
            variant="megamoe_fused", stage="fused_dispatch_ffn_combine",
            routing=mega_routing, tokens=tokens, hidden_size=hidden,
            intermediate_size=local_expert_inter, dtype=rctx.act_dtype,
            dispatch_dtype=dispatch_dtype, combine_dtype=rctx.act_dtype,
            fused_mc2_mode=decision.effective_fused_mc2, top_k=top_k,
            dispatch_link_bytes=disp_remote, combine_link_bytes=comb_remote,
            local_expert_rows=Slot.of(routed_rows),
            activation_scale_bytes=routed_rows * scale_row_b,
            activation_scale_bytes_per_row=Slot.of(scale_row_b) if scale_row_b > 0 else EMPTY_SLOT,
        )
        fused_out = builder.moe_transport(
            normed, kind="megamoe", axis="ep", world_size=ep, stage="fused_dispatch_ffn_combine",
            output_rows=Slot.of(tokens), family=Slot.of(make_op_family("megamoe")),
            dispatch_spec=Slot.of(mega_spec), megamoe_geometry=Slot.of(fused_geo), routing=mega_routing,
            extra_inputs=((PortName("expert_ids"), routing_ids), (PortName("routing_weights"), routing_weights)),
            name="unpack", capture=capture,
        )[0]
        return MoeDispatchArtifacts(
            decision, eplb, fused_out, group_rows, mega_routing, None, None, None,
            disp_op_id, (), fused_out, Slot.of(fused_geo), decision.effective_fused_mc2, partition,
        )

    if decision.mode == "mc2_staged":
        mc2_act_q: Literal["none", "dynamic_quant", "dynamic_mx_quant"] = (
            "none" if routed_qplan is None
            else ("dynamic_quant" if routed_qplan.act_quant_kind == "static_quant" else routed_qplan.act_quant_kind)
        )
        bundle = build_mc2_staged_bundle(
            arch_family=rctx.scenario.hardware.arch_family, ep=ep, hidden=hidden, top_k=top_k,
            logical_experts=eplb.logical_experts, local_physical_experts=eplb.local_physical_experts,
            act_dtype=rctx.act_dtype,
            act_quant_kind=mc2_act_q,
            quant_act_dtype=quant_disp_dt,
            linear_method=routed_qplan.linear_method if routed_qplan is not None else "dense",
            is_mx=routed_qplan.is_mx if routed_qplan is not None else False,
            partition=partition, load=load,
        )
        if not is_a5:
            count_bytes = float(eplb.logical_experts * _INT32_BYTES) / float(ep)
            fwd_mat = tuple(
                tuple(val + count_bytes if s != d else 0.0 for d, val in enumerate(row))
                for s, row in enumerate(bundle.forward_phase.route_matrix_bytes)
            )
            bundle = replace(bundle, forward_phase=replace(bundle.forward_phase, route_matrix_bytes=fwd_mat))
        elif all(val == 0.0 for row in bundle.forward_phase.route_matrix_bytes for val in row):
            status_bytes = float(eplb.local_physical_experts * _A5_STATUS_REC_BYTES) / float(ep)
            fwd_mat = tuple(
                tuple(status_bytes if s != d else 0.0 for d in range(ep))
                for s in range(ep)
            )
            bundle = replace(bundle, forward_phase=replace(bundle.forward_phase, route_matrix_bytes=fwd_mat))
        extra_list: list[TensorGeometry] = []
        if bundle.scale_dtype.present:
            sc_cap_shape = (bundle.capacity_rows, *bundle.scale_shape[1:]) if bundle.scale_shape else (bundle.capacity_rows,)
            sc_lay = TensorLayoutDeclaration(shape=Slot.of(bundle.scale_shape), storage_shape=Slot.of(sc_cap_shape))
            extra_list.append(TensorGeometry(PortName("activation_scales"), bundle.scale_dtype, Slot.of(bundle.scale_shape), layout=Slot.of(sc_lay)))
        assist_port = PortName("assist_info_for_combine" if is_a5 else "assist_info")
        counts_port = PortName("ep_recv_counts" if is_a5 else "ep_send_counts")
        extra_list.extend((
            TensorGeometry(assist_port, Slot.of(DTypeCode.INT32), Slot.of((bundle.assist_words,))),
            TensorGeometry(PortName("expert_token_nums"), Slot.of(DTypeCode.INT64), Slot.of((eplb.local_physical_experts,))),
            TensorGeometry(counts_port, Slot.of(DTypeCode.INT32), Slot.of((ep * eplb.local_physical_experts,))),
        ))
        if not is_a5:
            extra_list.append(TensorGeometry(PortName("tp_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((1,))))
        extra_list.append(TensorGeometry(PortName("expand_scales"), Slot.of(DTypeCode.FP32), Slot.of((bundle.capacity_rows,))))
        resized_x = partition.local_allocated_tokens != normed.layout.shape[0]
        disp_x = (
            builder.materialize_view(
                replace(normed, layout=SchemaTensorLayout.contiguous((partition.local_allocated_tokens, hidden))),
                name="dispatch_capture_view",
            )
            if resized_x else normed
        )
        disp_outs = builder.moe_transport(
            disp_x, kind="mc2_protocol", axis="ep", world_size=ep, stage="dispatch",
            output_rows=Slot.of(routed_rows), output_dtype=Slot.of(bundle.payload_dtype),
            family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=EMPTY_SLOT,
            extra_inputs=((PortName("expert_ids"), routing_ids),),
            extra_outputs=tuple(extra_list), name="dispatch", capture=capture,
        )
        by_out = {val.output: val for val in disp_outs[1:]}
        meta_ports = tuple(
            (pname, by_out[pname.value])
            for pname in (assist_port, counts_port, PortName("expand_scales"))
            if pname.value in by_out
        )
        return MoeDispatchArtifacts(
            decision=decision, eplb=eplb, expert_in=disp_outs[0], group_rows=group_rows, ep_routing=ep_routing,
            local_inverse_idx=None, gathered_weights=None, local_pack_spec=None,
            dispatch_op_id=disp_op_id, allgather_op_ids=(), fused_output=None,
            megamoe_geometry=EMPTY_SLOT, megamoe_level=0, partition=partition,
            expected_active_experts=exp_act, mc2_bundle=bundle, mc2_meta_ports=meta_ports,
            dispatch_quantized=bundle.dispatch_quant != "none",
            dispatch_scale=by_out.get("activation_scales"),
        )

    if decision.mode == "allgather":
        ag_quant = ag_sp and routed_qplan is not None and routed_qplan.act_quant_kind != "none"
        pack_dt = routed_qplan.quant_act_dtype if (ag_quant and routed_qplan is not None) else rctx.act_dtype
        pack_name = "pack" if ag_quant else "dispatch"
        ag_disp_id = f"{ctx.prefix}.{pack_name}"
        expert_in, inv_idx, pack_spec = _emit_local_permute(
            builder, normed, routing_ids, tokens=ag_tokens, hidden=hidden, routed_rows=routed_rows,
            eplb=eplb, top_k=top_k, act_dtype=pack_dt, use_v2=decision.use_v2_local_routing, name=pack_name, capture=capture,
        )
        ag_sc_dt: Slot[DTypeCode] = EMPTY_SLOT
        ag_sc_sh: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = ()
        ag_sc_b, ag_sc_grp = 0, 0
        if ag_quant and routed_qplan is not None:
            ag_sc_dt = Slot.of(DTypeCode.FP8_E8M0 if routed_qplan.is_mx else routed_qplan.scale_dtype.value)
            if routed_qplan.is_mx:
                ag_sc_sh, ag_sc_grp = (routed_rows, hidden // 64, 2), 32
            elif routed_qplan.activation_group_size > 0:
                ag_sc_sh = (routed_rows, math.ceil(hidden / routed_qplan.activation_group_size))
                ag_sc_grp = routed_qplan.activation_group_size
            else:
                ag_sc_sh, ag_sc_grp = (routed_rows,), hidden
            ag_sc_b = routed_rows * scale_row_b
        return MoeDispatchArtifacts(
            decision, eplb, expert_in, group_rows, ep_routing, inv_idx, routing_weights, pack_spec,
            ag_disp_id, allgather_op_ids, None, EMPTY_SLOT, 0, partition,
            dispatch_quantized=ag_quant, dispatch_scale_dtype=ag_sc_dt, dispatch_scale_shape=ag_sc_sh,
            dispatch_scale_bytes=ag_sc_b, dispatch_scale_group=ag_sc_grp,
            allgather_axis=ag_axis, allgather_group=ag_group, allgather_sp_active=ag_sp,
            allgather_quant_plan=routed_qplan if ag_quant else None,
        )

    if decision.mode in {"alltoall", "alltoallv", "ep_alltoall"}:
        kind_lit: Literal["alltoall", "alltoallv"] = "alltoallv" if decision.mode == "alltoallv" else "alltoall"
        var_lit: Literal["moe_alltoall", "moe_alltoallv", "moe_ep_alltoall_low_latency"] = (
            "moe_alltoallv" if decision.mode == "alltoallv"
            else ("moe_ep_alltoall_low_latency" if decision.mode == "ep_alltoall" else "moe_alltoall")
        )
        a2a_in: TensorValue = normed
        a2a_inv: TensorValue | None = None
        a2a_pack: MoeRoutingKernelSpec | None = None
        disp_quant, a2a_sc_b, a2a_sc_grp, a2a_sc_dt = False, 0, 0, Slot[DTypeCode].empty()
        a2a_sc_sh: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = ()
        a2a_extra_outs: tuple[TensorGeometry, ...] = ()
        if decision.mode == "alltoall":
            packed, a2a_inv, a2a_pack = _emit_local_permute(
                builder, normed, routing_ids, tokens=partition.local_allocated_tokens, hidden=hidden,
                routed_rows=routed_rows, eplb=eplb, top_k=top_k, act_dtype=rctx.act_dtype,
                use_v2=decision.use_v2_local_routing, name="pack", capture=capture,
            )
            a2a_in = packed
            if routed_qplan is not None and routed_qplan.act_quant_kind != "none":
                q_pair = (
                    builder.dynamic_mx_quant(packed, dtype=routed_qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name="pack_quant")
                    if routed_qplan.act_quant_kind == "dynamic_mx_quant"
                    else builder.dynamic_quant(
                        packed, dtype=routed_qplan.quant_act_dtype, scale_dtype=routed_qplan.scale_dtype.value,
                        group=routed_qplan.activation_group_size, name="pack_quant",
                    )
                )
                a2a_in, disp_quant = q_pair.payload, True
                a2a_sc_dt = Slot.of(DTypeCode.FP8_E8M0 if routed_qplan.is_mx else routed_qplan.scale_dtype.value)
                if routed_qplan.is_mx:
                    a2a_sc_sh = (routed_rows, hidden // 64, 2)
                    a2a_sc_grp = 32
                elif routed_qplan.activation_group_size > 0:
                    a2a_sc_sh = (routed_rows, math.ceil(hidden / routed_qplan.activation_group_size))
                    a2a_sc_grp = routed_qplan.activation_group_size
                else:
                    a2a_sc_sh = (routed_rows,)
                    a2a_sc_grp = hidden
                a2a_sc_b = routed_rows * scale_row_b
                a2a_extra_outs = (TensorGeometry(PortName("activation_scales"), a2a_sc_dt, Slot.of(a2a_sc_sh)),)
        disp_spec = MoeDispatchKernelSpec(
            variant=var_lit, stage="dispatch", routing=ep_routing, tokens=partition.local_allocated_tokens, hidden_size=hidden,
            intermediate_size=local_expert_inter, dtype=rctx.act_dtype, dispatch_dtype=quant_disp_dt,
            combine_dtype=rctx.act_dtype, top_k=top_k, activation_scale_bytes=routed_rows * scale_row_b,
            activation_scale_bytes_per_row=Slot.of(scale_row_b) if scale_row_b > 0 else EMPTY_SLOT,
        )
        a2a_outs = builder.moe_transport(
            a2a_in, kind=kind_lit, axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows),
            output_dtype=Slot.of(quant_disp_dt) if disp_quant else EMPTY_SLOT,
            family=Slot.of(make_op_family(kind_lit)), dispatch_spec=Slot.of(disp_spec),
            extra_inputs=() if decision.mode == "alltoall" else ((PortName("routing"), routing_ids),),
            extra_outputs=a2a_extra_outs, name="dispatch", capture=capture,
        )
        expert_in = a2a_outs[0]
        a2a_scale = a2a_outs[1] if (disp_quant and len(a2a_outs) > 1) else None
        reorder_op_id = ""
        reorder_inv: TensorValue | None = None
        if decision.mode == "alltoall" and eplb.local_physical_experts > 1:
            reorder_dt = quant_disp_dt if disp_quant else rctx.act_dtype
            reorder_inputs: tuple[tuple[PortName, TensorValue], ...] = (
                ((PortName("x"), a2a_outs[0]), (PortName("activation_scales"), a2a_scale))
                if (disp_quant and a2a_scale is not None)
                else ((PortName("x"), a2a_outs[0]),)
            )
            reorder_out_geos: tuple[TensorGeometry, ...] = (
                TensorGeometry(PortName("output"), Slot.of(reorder_dt), Slot.of((routed_rows, hidden))),
                TensorGeometry(PortName("inverse_reorder_map"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))),
            )
            if disp_quant and a2a_scale is not None:
                reorder_out_geos += (
                    TensorGeometry(PortName("activation_scales"), a2a_sc_dt, Slot.of(a2a_sc_sh)),
                )
            reorder_outs = builder.native_vector(
                reorder_inputs, family=make_op_family("routing"), output_dtype=Slot.of(reorder_dt),
                native_call=Slot.of(NativeCallDeclaration(outputs=reorder_out_geos)),
                name="moe_receive_reorder", capture=capture,
            )
            expert_in = reorder_outs[0]
            reorder_inv = reorder_outs[1]
            if disp_quant and len(reorder_outs) > 2:
                a2a_scale = reorder_outs[2]
            reorder_op_id = f"{ctx.prefix}.moe_receive_reorder"
        return MoeDispatchArtifacts(
            decision, eplb, expert_in, group_rows, ep_routing, a2a_inv, None, a2a_pack,
            disp_op_id, (), None, EMPTY_SLOT, 0, partition, dispatch_quantized=disp_quant,
            dispatch_scale_dtype=a2a_sc_dt, dispatch_scale_shape=a2a_sc_sh,
            dispatch_scale_bytes=a2a_sc_b, dispatch_scale_group=a2a_sc_grp,
            dispatch_scale=a2a_scale, reorder_op_id=reorder_op_id, reorder_inv_map=reorder_inv,
        )

    expert_in, inv_idx, pack_spec = _emit_local_permute(
        builder, normed, routing_ids, tokens=tokens, hidden=hidden, routed_rows=routed_rows,
        eplb=eplb, top_k=top_k, act_dtype=rctx.act_dtype, use_v2=decision.use_v2_local_routing, name="dispatch", capture=capture,
    )
    return MoeDispatchArtifacts(
        decision, eplb, expert_in, group_rows, ep_routing, inv_idx, None, pack_spec,
        disp_op_id, (), None, EMPTY_SLOT, 0, partition,
    )


def emit_moe_combine(
    ctx: LayerBuildContext,
    builder: LogicalGraphBuilder,
    expert_down: TensorValue,
    routing_weights: TensorValue,
    *,
    dispatch: MoeDispatchArtifacts,
    local_expert_inter: int,
    top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
    latent_width: int | None = None,
    preserve_unpack_rows: bool = False,
) -> tuple[TensorValue, MoeRoutingKernelSpec | None, str]:
    """Emit MoE combine / unpermute SSA nodes matching ``dispatch.decision``."""
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    tokens = routing_weights.layout.shape[0]
    hidden = latent_width if latent_width is not None else rctx.model.hidden_size
    decision = dispatch.decision

    if decision.mode == "mc2_staged":
        out_rows = (
            max(dispatch.partition.local_allocated_tokens, tokens)
            if preserve_unpack_rows else dispatch.partition.local_allocated_tokens
        )
        comb_extra = (*dispatch.mc2_meta_ports, (PortName("weights"), routing_weights))
        routed_out = builder.moe_transport(
            expert_down, kind="mc2_protocol", axis="ep", world_size=ep, stage="combine",
            output_rows=Slot.of(out_rows), family=Slot.of(make_op_family("mc2_protocol")),
            dispatch_spec=EMPTY_SLOT, extra_inputs=comb_extra, name="unpack", capture=capture,
        )[0]
        if out_rows != tokens and not preserve_unpack_rows:
            routed_out = replace(routed_out, layout=SchemaTensorLayout.contiguous((tokens, hidden)))
        return routed_out, None, ""

    if decision.mode in {"alltoall", "alltoallv", "ep_alltoall"}:
        kind_lit: Literal["alltoall", "alltoallv"] = "alltoallv" if decision.mode == "alltoallv" else "alltoall"
        var_lit: Literal["moe_alltoall", "moe_alltoallv", "moe_ep_alltoall_low_latency"] = (
            "moe_alltoallv" if decision.mode == "alltoallv"
            else ("moe_ep_alltoall_low_latency" if decision.mode == "ep_alltoall" else "moe_alltoall")
        )
        comb_rows = max(1, dispatch.partition.local_allocated_tokens * top_k) if decision.mode == "alltoall" else tokens
        comb_spec = MoeDispatchKernelSpec(
            variant=var_lit, stage="combine", routing=dispatch.ep_routing,
            tokens=dispatch.partition.local_allocated_tokens, hidden_size=hidden,
            intermediate_size=local_expert_inter, dtype=rctx.act_dtype, top_k=top_k,
        )
        comb_in = expert_down
        if decision.mode == "alltoall" and dispatch.reorder_inv_map is not None:
            unorder_call = NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(rctx.act_dtype), Slot.of(expert_down.layout.shape)),),
            )
            comb_in = builder.native_vector(
                ((PortName("x"), expert_down), (PortName("inverse_reorder_map"), dispatch.reorder_inv_map)),
                family=make_op_family("routing"), output_dtype=Slot.of(rctx.act_dtype),
                native_call=Slot.of(unorder_call), name="moe_combine_unorder", capture=capture,
            )[0]
        combined = builder.moe_transport(
            comb_in, kind=kind_lit, axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(comb_rows),
            family=Slot.of(make_op_family(kind_lit)), dispatch_spec=Slot.of(comb_spec), name="combine", capture=capture,
        )[0]
        if decision.mode == "alltoall" and dispatch.local_inverse_idx is not None:
            unp_rows = dispatch.partition.local_allocated_tokens
            unpack_spec = MoeRoutingKernelSpec(
                variant="moe_unpermute_finalize", tokens=unp_rows, hidden_size=hidden,
                num_experts=dispatch.eplb.logical_experts, top_k=top_k, dtype=rctx.act_dtype, output_dtype=rctx.act_dtype,
            )
            unperm_sym = (
                f"{cann_symbols.CANN_CALL_NAMESPACE}MoeFinalizeRouting"
                if decision.use_v2_local_routing else cann_symbols.MoeTokenUnpermute
            )
            unpack_call = NativeCallDeclaration(
                native_kinds=(unperm_sym,),
                outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((unp_rows, hidden))),),
            )
            unp = builder.native_vector(
                ((PortName("x"), combined), (PortName("inverse_indices"), dispatch.local_inverse_idx), (PortName("weights"), routing_weights)),
                family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="unpack", capture=capture,
            )[0]
            if unp_rows != tokens and not preserve_unpack_rows:
                unp = replace(unp, layout=SchemaTensorLayout.contiguous((tokens, hidden)))
            return unp, unpack_spec, f"{ctx.prefix}.unpack"
        return combined, None, ""

    assert dispatch.local_inverse_idx is not None
    out_rows = (rctx.active_tokens * dispatch.allgather_group) if decision.mode == "allgather" else tokens
    w_in = dispatch.gathered_weights if (decision.mode == "allgather" and dispatch.gathered_weights is not None) else routing_weights
    unpack_spec = MoeRoutingKernelSpec(
        variant="moe_unpermute_finalize", tokens=out_rows, hidden_size=hidden,
        num_experts=dispatch.eplb.logical_experts, top_k=top_k, dtype=rctx.act_dtype, output_dtype=rctx.act_dtype,
    )
    unperm_sym = (
        f"{cann_symbols.CANN_CALL_NAMESPACE}MoeFinalizeRouting"
        if decision.use_v2_local_routing else cann_symbols.MoeTokenUnpermute
    )
    unpack_call = NativeCallDeclaration(
        native_kinds=(unperm_sym,),
        outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((out_rows, hidden))),),
    )
    unpermuted = builder.native_vector(
        ((PortName("x"), expert_down), (PortName("inverse_indices"), dispatch.local_inverse_idx), (PortName("weights"), w_in)),
        family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="unpack", capture=capture,
    )[0]
    if decision.mode == "allgather":
        routed_out = unpermuted
        if dispatch.allgather_group > 1:
            routed_out = builder.collective(
                unpermuted, kind="reduce_scatter", axis=dispatch.allgather_axis,
                group_size=dispatch.allgather_group, dim=0,
                name=f"moe_{dispatch.allgather_axis}_reduce_scatter", capture=capture,
            )
        if rctx.scenario.parallel.tp > 1 and not dispatch.allgather_sp_active:
            routed_out = builder.collective(
                routed_out, kind="allreduce", axis="tp", group_size=rctx.scenario.parallel.tp,
                name="moe_output_reduce", capture=capture,
            )
        return routed_out, unpack_spec, f"{ctx.prefix}.unpack"
    return unpermuted, unpack_spec, f"{ctx.prefix}.unpack"


def _resolve_force_eplb_ledger(
    ctx: LayerBuildContext,
    dispatch: MoeDispatchArtifacts,
) -> Slot[ExpertAssignmentLedger]:
    rctx = ctx.replica_ctx
    rt = rctx.bundle.case.runtime
    force_src = rt.kernels.get("force_eplb_source")
    if not isinstance(force_src, Mapping) or force_src.get("kind") != "ascend_allgather_force_eplb":
        return EMPTY_SLOT
    par = rctx.scenario.parallel
    ep = par.ep
    experts = ctx.plan.num_experts
    top_k = ctx.plan.top_k
    toks = rctx.active_tokens
    if ep <= 1 or experts <= 0 or experts % ep != 0 or top_k <= 0 or toks <= 0:
        return EMPTY_SLOT
    if rt.routing.get("policy") != "balanced":
        return EMPTY_SLOT
    ag_group = dispatch.allgather_group if dispatch.decision.mode == "allgather" else ep
    total = toks * ag_group
    owner = (rctx.replica * min(par.tp, ep)) % ep
    rows_base, extra = divmod(max(0, total - toks), ep - 1)
    allocated = tuple(
        toks if rank == owner else rows_base + int((rank - (rank > owner)) < extra)
        for rank in range(ep)
    )
    valid = allocated
    banks = experts // ep
    expert_counts = [0] * experts
    traffic = [[0] * ep for _ in range(ep)]
    for src, row_cnt in enumerate(valid):
        rounds, tail = divmod(row_cnt * top_k, experts)
        start = ((allocated[src] * top_k + 1) * src) % experts
        for residue in range(experts):
            cnt = rounds + int((residue - start) % experts < tail)
            dest, bank = residue % ep, residue // ep
            expert_counts[dest * banks + bank] += cnt
            traffic[src][dest] += cnt
    rank_expert_rows = tuple(tuple(expert_counts[r * banks : (r + 1) * banks]) for r in range(ep))
    return Slot.of(ExpertAssignmentLedger(
        "source_force_eplb_masked_integer_counts",
        sum(valid),
        tuple(expert_counts),
        rank_expert_rows[owner],
        tuple(sum(bank) for bank in rank_expert_rows),
        "contiguous_ep",
        "source_cursor_and_active_mask_exact_integer_matrix",
        rank_expert_rows=rank_expert_rows,
        peer_assignment_rows=tuple(tuple(row) for row in traffic),
        valid_token_rank_counts=valid,
        allocated_global_tokens=Slot.of(sum(allocated)),
    ))


def _rescale_rows_spec(spec: TensorSpec, new_rows: int) -> TensorSpec:
    if not spec.shape or spec.shape[0] == new_rows:
        return spec
    new_sh = (new_rows, *spec.shape[1:])
    elems = math.prod(new_sh)
    return replace(spec, shape=new_sh, logical_bytes=round(elems * dtype_bytes(spec.dtype.value)))


def _rename_node_primary_output(
    nodes: list[LogicalOpNode],
    src_id: str,
    old_name: str,
    new_name: str,
    *,
    allowed_kinds: frozenset[str] | None = None,
) -> None:
    """Rename a producer's primary output port and synchronize all consumer bindings."""
    src_idx = next((i for i, n in enumerate(nodes) if n.op_id == src_id), -1)
    if src_idx < 0:
        return
    src_n = nodes[src_idx]
    if allowed_kinds is not None and src_n.semantic_kind not in allowed_kinds:
        return
    if not src_n.logical_outputs or src_n.logical_outputs[0].name != old_name:
        return
    new_outs = (replace(src_n.logical_outputs[0], name=new_name), *src_n.logical_outputs[1:])
    new_t_outs = tuple(
        replace(tg, port=PortName(new_name)) if tg.port.value == old_name else tg
        for tg in src_n.ports.tensor_outputs
    )
    nodes[src_idx] = replace(
        src_n,
        logical_outputs=new_outs,
        ports=replace(src_n.ports, primary_output=Slot.of(PortName(new_name)), tensor_outputs=new_t_outs),
    )
    for k, cn in enumerate(nodes):
        if any(p == src_id and o == old_name for _, p, o in cn.input_producers):
            idx_set = {i for i, p, o in cn.input_producers if p == src_id and o == old_name}
            new_ip = tuple(
                (i, p, new_name) if (p == src_id and o == old_name) else (i, p, o)
                for i, p, o in cn.input_producers
            )
            new_in = tuple(
                replace(sp, name=new_name) if idx_i in idx_set and sp.name == old_name else sp
                for idx_i, sp in enumerate(cn.logical_inputs)
            )
            new_ib = (
                Slot.of(tuple(
                    replace(b, port=PortName(new_name))
                    if b.producer.value == src_id and b.port.value == old_name else b
                    for b in cn.ports.input_bindings.value
                ))
                if cn.ports.input_bindings.present else cn.ports.input_bindings
            )
            new_t_in = tuple(
                replace(tg, producer_port=Slot.of(PortName(new_name)))
                if tg.producer == Slot.of(NodeId(src_id)) and tg.producer_port == Slot.of(PortName(old_name)) else tg
                for tg in cn.ports.tensor_inputs
            )
            nodes[k] = replace(
                cn, input_producers=new_ip, logical_inputs=new_in,
                ports=replace(cn.ports, input_bindings=new_ib, tensor_inputs=new_t_in),
            )


def _patch_allgather_nodes(
    nodes: list[LogicalOpNode],
    *,
    ctx: LayerBuildContext,
    dispatch: MoeDispatchArtifacts,
    top_k: int,
) -> None:
    """[Cohesive-Pipeline] Align AllGather collectives, optional SP quantization scales, and DP/EP group axes."""
    rctx = ctx.replica_ctx
    prefix = ctx.prefix
    hidden_ag_id = f"{prefix}.moe_hidden_gather"
    logits_ag_id = f"{prefix}.moe_logits_gather"
    gating_id = f"{prefix}.moe_gating_topk"
    scale_ag_id = f"{prefix}.moe_scale_gather"
    quant_id = f"{prefix}.moe_input_quant"
    ag_group = dispatch.allgather_group
    ag_axis = dispatch.allgather_axis
    ag_tokens = rctx.active_tokens * ag_group
    ep = rctx.scenario.parallel.ep

    if ag_group <= 1:
        rewire: dict[str, str] = {}
        kept: list[LogicalOpNode] = []
        for node in nodes:
            if node.op_id in {hidden_ag_id, logits_ag_id} and node.data_deps:
                rewire[node.op_id] = node.data_deps[0]
                continue
            kept.append(node)
        if rewire:
            for j, node in enumerate(kept):
                new_deps = tuple(dst if (dst := rewire.get(d)) is not None else d for d in node.data_deps)
                new_ip = tuple((i, dst if (dst := rewire.get(p)) is not None else p, o) for i, p, o in node.input_producers)
                new_ib = (
                    Slot.of(tuple(
                        replace(b, producer=NodeId(dst)) if (dst := rewire.get(b.producer.value)) is not None else b
                        for b in node.ports.input_bindings.value
                    ))
                    if node.ports.input_bindings.present else node.ports.input_bindings
                )
                new_ti = tuple(
                    replace(tg, producer=Slot.of(NodeId(dst)))
                    if tg.producer.present and (dst := rewire.get(tg.producer.value.value)) is not None else tg
                    for tg in node.ports.tensor_inputs
                )
                updated = node
                if (
                    new_deps != node.data_deps or new_ip != node.input_producers
                    or new_ib != node.ports.input_bindings or new_ti != node.ports.tensor_inputs
                ):
                    updated = replace(
                        updated, data_deps=new_deps, input_producers=new_ip,
                        ports=replace(updated.ports, input_bindings=new_ib, tensor_inputs=new_ti),
                    )
                if updated.op_id == gating_id and ep > 1:
                    new_in = tuple(_rescale_rows_spec(s, ag_tokens) for s in updated.logical_inputs)
                    new_out = tuple(_rescale_rows_spec(s, ag_tokens) for s in updated.logical_outputs)
                    updated = replace(updated, logical_inputs=new_in, logical_outputs=new_out)
                kept[j] = updated
            nodes[:] = kept
        return

    if not dispatch.allgather_sp_active:
        axis_name = Slot.of(AxisName(ag_axis))
        for j, node in enumerate(nodes):
            if node.op_id in {hidden_ag_id, logits_ag_id}:
                new_outs = tuple(_rescale_rows_spec(s, ag_tokens) for s in node.logical_outputs)
                new_t_outs = tuple(
                    replace(tg, shape=Slot.of((ag_tokens, *tg.shape.value[1:])))
                    if tg.shape.present and len(tg.shape.value) >= 1 else tg
                    for tg in node.ports.tensor_outputs
                )
                new_out_lay = (
                    Slot.of(TensorLayoutDeclaration(
                        shape=Slot.of(new_outs[0].shape), storage_shape=Slot.of(new_outs[0].shape),
                    ))
                    if new_outs else node.ports.output_layout
                )
                new_sem = (
                    Slot.of(replace(
                        node.semantics.value, comm_domain=ag_axis,
                        ordered_group_ranks=tuple(range(ag_group)),
                    ))
                    if node.semantics.present and isinstance(node.semantics.value, CollectiveSemantics)
                    else node.semantics
                )
                new_sharding = replace(
                    node.sharding, group_axis=axis_name, comm_axis=axis_name,
                    comm_group_size=Slot.of(ag_group),
                )
                new_attrs = replace(
                    node.logical_attrs, world_size=Slot.of(ag_group), group_axis=axis_name,
                )
                nodes[j] = replace(
                    node, logical_outputs=new_outs, sharding=new_sharding, semantics=new_sem,
                    logical_attrs=new_attrs,
                    ports=replace(node.ports, output_layout=new_out_lay, tensor_outputs=new_t_outs),
                )
            elif node.op_id == gating_id and ag_group != ep:
                new_in = tuple(_rescale_rows_spec(s, ag_tokens) for s in node.logical_inputs)
                new_out = tuple(_rescale_rows_spec(s, ag_tokens) for s in node.logical_outputs)
                new_t_in = tuple(
                    replace(tg, shape=Slot.of((ag_tokens, *tg.shape.value[1:])))
                    if tg.shape.present and len(tg.shape.value) >= 1 else tg
                    for tg in node.ports.tensor_inputs
                )
                new_t_out = tuple(
                    replace(tg, shape=Slot.of((ag_tokens, *tg.shape.value[1:])))
                    if tg.shape.present and len(tg.shape.value) >= 1 else tg
                    for tg in node.ports.tensor_outputs
                )
                nodes[j] = replace(
                    node, logical_inputs=new_in, logical_outputs=new_out,
                    ports=replace(node.ports, tensor_inputs=new_t_in, tensor_outputs=new_t_out),
                )
        return

    qplan = dispatch.allgather_quant_plan
    if qplan is None:
        return
    hidden_idx = next((j for j, n in enumerate(nodes) if n.op_id == hidden_ag_id), -1)
    logits_idx = next((j for j, n in enumerate(nodes) if n.op_id == logits_ag_id), -1)
    if hidden_idx < 0 or logits_idx < 0:
        return
    h_node = nodes[hidden_idx]
    if not h_node.logical_inputs or not h_node.data_deps:
        return
    src_in = h_node.logical_inputs[0]
    in_toks, width = src_in.shape[0], src_in.shape[-1]
    q_dt = qplan.quant_act_dtype
    sc_dt = DTypeCode.FP8_E8M0 if qplan.is_mx else qplan.scale_dtype.value
    qb = LogicalGraphBuilder(
        prefix=prefix, layer_idx=ctx.layer_idx, role=rctx.role,
        stage=ctx.stage, requests=rctx.request_ids,
    )
    src_tv = qb.input("x", src_in.shape, src_in.dtype, producer=NodeId(h_node.data_deps[0]))
    q_pair = (
        qb.dynamic_mx_quant(src_tv, dtype=q_dt, scale_dtype=sc_dt, name="moe_input_quant")
        if qplan.act_quant_kind == "dynamic_mx_quant"
        else qb.dynamic_quant(src_tv, dtype=q_dt, scale_dtype=sc_dt, group=qplan.activation_group_size, name="moe_input_quant")
    )
    qb.collective(q_pair.scale, kind="allgather", axis="ep", group_size=ep, dim=0, name="moe_scale_gather")
    q_nodes = qb.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx)
    quant_node, scale_gather_node = q_nodes[0], q_nodes[1]
    quant_node = replace(quant_node, ports=replace(quant_node.ports, input_bindings=EMPTY_SLOT))
    q_elem_b = dtype_bytes(q_dt.value)
    new_h_in = (TensorSpec("payload", (in_toks, width), q_dt, round(in_toks * width * q_elem_b)),)
    new_h_out = (TensorSpec("output", (ag_tokens, width), q_dt, round(ag_tokens * width * q_elem_b)),)
    nodes[hidden_idx] = replace(
        h_node,
        data_deps=(quant_id,),
        input_producers=((0, quant_id, "payload"),),
        logical_inputs=new_h_in,
        logical_outputs=new_h_out,
        logical_attrs=replace(h_node.logical_attrs, comm_dtype=Slot.of(q_dt)),
        quant=replace(h_node.quant, input_format=Slot.of(q_dt), output_format=Slot.of(q_dt)),
        ports=replace(
            h_node.ports,
            output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((ag_tokens, width)), storage_shape=Slot.of((ag_tokens, width)))),
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(q_dt), Slot.of((in_toks, width))),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(q_dt), Slot.of((ag_tokens, width))),),
        ),
    )
    nodes.insert(logits_idx + 1, scale_gather_node)
    nodes.insert(hidden_idx, quant_node)
    pack_id = dispatch.dispatch_op_id
    for j, node in enumerate(nodes):
        if node.op_id == pack_id:
            sc_shape = dispatch.dispatch_scale_shape
            sc_bytes = dispatch.dispatch_scale_bytes
            sc_spec = TensorSpec("activation_scales", sc_shape, sc_dt, sc_bytes)
            sc_geom = TensorGeometry(PortName("activation_scales"), Slot.of(sc_dt), Slot.of(sc_shape))
            pack_deps = (*node.data_deps, scale_ag_id) if scale_ag_id not in node.data_deps else node.data_deps
            pack_ops = replace(
                node.execution.operands.value_or(OperandExecutionDeclaration()),
                activation_scale_producer=Slot.of(NodeId(scale_ag_id)),
            )
            pack_in = (
                (
                    replace(
                        node.logical_inputs[0], dtype=q_dt,
                        logical_bytes=round(math.prod(node.logical_inputs[0].shape) * q_elem_b),
                    ),
                    *node.logical_inputs[1:],
                )
                if node.logical_inputs else node.logical_inputs
            )
            nodes[j] = replace(
                node,
                data_deps=pack_deps,
                logical_inputs=pack_in,
                logical_outputs=(*node.logical_outputs, sc_spec),
                ports=replace(
                    node.ports,
                    payload_producer=Slot.of(NodeId(hidden_ag_id)),
                    tensor_outputs=(*node.ports.tensor_outputs, sc_geom),
                ),
                quant=replace(
                    node.quant,
                    input_format=Slot.of(q_dt),
                    output_format=Slot.of(q_dt),
                    activation_scale_format=Slot.of(parse_scale_format(sc_dt.value)),
                    activation_scale_shape=Slot.of(sc_shape),
                    activation_scale_bytes=Slot.of(float(sc_bytes)),
                    activation_group_size=Slot.of(dispatch.dispatch_scale_group),
                ),
                execution=replace(node.execution, operands=Slot.of(pack_ops)),
            )


def patch_moe_transport_nodes(
    nodes: list[LogicalOpNode], *, ctx: LayerBuildContext, dispatch: MoeDispatchArtifacts,
    routing_ids: TensorValue, local_unpack_spec: MoeRoutingKernelSpec | None,
    unpermute_op_id: str, top_k: int, num_shared_experts: int,
    routed_quant_contract: Slot[OpQuantContract], megamoe_members: tuple[LogicalOpNode, ...] = (),
) -> None:
    """[Cohesive-Pipeline] Apply typed ABI, routing realization, and MegaMoE declarations onto emitted nodes."""
    rctx = ctx.replica_ctx
    ep, decision, eplb = rctx.scenario.parallel.ep, dispatch.decision, dispatch.eplb
    ep_rank = rctx.replica % max(1, ep)
    disp_op_id, pack_op_id = dispatch.dispatch_op_id, f"{ctx.prefix}.pack"
    comb_op_id = f"{ctx.prefix}.unpack" if decision.mode in {"mc2_staged", "local"} else f"{ctx.prefix}.combine"
    reorder_op_id = dispatch.reorder_op_id
    unorder_op_id = f"{ctx.prefix}.moe_combine_unorder" if reorder_op_id else ""
    expert_up_id, expert_down_id = f"{ctx.prefix}.expert_up", f"{ctx.prefix}.expert_down"
    expert_swiglu_id = f"{ctx.prefix}.expert_swiglu"
    expert_up_q_id, expert_down_q_id = f"{ctx.prefix}.expert_up_quant", f"{ctx.prefix}.expert_down_quant"
    force_eplb_ledger = _resolve_force_eplb_ledger(ctx, dispatch)
    mc2_cap = dispatch.mc2_bundle.capacity_rows if (decision.mode == "mc2_staged" and dispatch.mc2_bundle is not None) else 0
    shared_views: tuple[TensorGeometry, ...] = (
        (TensorGeometry(PortName("shared_gate")), TensorGeometry(PortName("shared_up")), TensorGeometry(PortName("shared_down")))
        if decision.fuse_shared_expert else ()
    )
    transport_by_mode: dict[MoeTransportMode, MoeTransportKind] = {
        "alltoall": "alltoall", "alltoallv": "alltoallv", "ep_alltoall": "ep_alltoall", "allgather": "allgather",
    }

    def _with_capacity_outputs(n: LogicalOpNode, cap: int, *, expand_ports: frozenset[str]) -> LogicalOpNode:
        if not n.logical_outputs or len(n.logical_outputs[0].shape) < 1 or cap <= n.logical_outputs[0].shape[0]:
            return n
        prim = n.logical_outputs[0]
        prim_cap = (cap, *prim.shape[1:])
        out_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(prim.shape), storage_shape=Slot.of(prim_cap)))
        t_outs = tuple(
            TensorGeometry(
                PortName(sp.name), Slot.of(sp.dtype), Slot.of(sp.shape),
                layout=Slot.of(TensorLayoutDeclaration(
                    shape=Slot.of(sp.shape),
                    storage_shape=Slot.of((cap, *sp.shape[1:]) if sp.name in expand_ports else sp.shape),
                )),
            )
            for sp in n.logical_outputs
        )
        return replace(n, ports=replace(n.ports, output_layout=out_lay, tensor_outputs=t_outs))

    for idx, node in enumerate(nodes):
        if node.op_id == disp_op_id:
            if decision.mode == "megamoe":
                base_abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
                eff_q = routed_quant_contract.value if routed_quant_contract.present else node.quant
                if (
                    rctx.scenario.hardware.arch_family == "A3"
                    and eff_q.weight_dtype == Slot.of(DTypeCode.INT4)
                    and eff_q.input_format == Slot.of(DTypeCode.INT8)
                ):
                    eff_q = replace(
                        eff_q,
                        compute_dtype=Slot.of(DTypeCode.INT4),
                        compute_format=Slot.of(DTypeCode.INT4),
                        linear_method=Slot.of("w4a8"),
                    )
                member_ids = tuple(m.op_id for m in megamoe_members)
                bf16_dfc_call = (
                    Slot.of(NativeCallDeclaration(
                        abi_id=Slot.of(DISPATCH_FFN_COMBINE_BF16),
                        native_kinds=(DISPATCH_FFN_COMBINE_BF16,),
                        source=Slot.of(_DISPATCH_FFN_BF16_SOURCE),
                    ))
                    if (
                        rctx.scenario.hardware.arch_family == "A3"
                        and dispatch.megamoe_level == 1
                        and eff_q.weight_dtype == Slot.of(DTypeCode.BF16)
                    )
                    else node.execution.lowering.native_call
                )
                nodes[idx] = replace(
                    node, quant=eff_q, contraction_members=megamoe_members,
                    logical_attrs=replace(
                        node.logical_attrs,
                        abi=Slot.of(replace(base_abi, comm_stage=Slot.of("fused_dispatch_ffn_combine"))),
                        enable_fused_mc2=Slot.of(dispatch.megamoe_level), megamoe_geometry_eligible=Slot.of(True),
                        ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(eplb.logical_experts),
                        shared_experts_per_rank=(Slot.of(num_shared_experts) if decision.fuse_shared_expert else EMPTY_SLOT),
                        source_views=(*node.logical_attrs.source_views, *shared_views),
                    ),
                    execution=replace(
                        node.execution,
                        lowering=replace(node.execution.lowering, native_call=bf16_dfc_call),
                        fusion=replace(node.execution.fusion, fusion_semantic_ids=member_ids or node.execution.fusion.fusion_semantic_ids),
                        moe=replace(
                            node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                            fused_mc2_level=Slot.of(dispatch.megamoe_level), megamoe_geometry=dispatch.megamoe_geometry,
                            routing_realization=dispatch.ep_routing, ffn_category=Slot.of("routed_expert"),
                        ),
                    ),
                )
            elif decision.mode == "mc2_staged" and dispatch.mc2_bundle is not None:
                patched = patch_mc2_staged_node(
                    node, ep=ep, ep_rank=ep_rank, top_k=top_k, num_experts=eplb.logical_experts,
                    native_sym=decision.mc2_dispatch_native, comm_stage="dispatch",
                    bundle=dispatch.mc2_bundle, act_dtype=rctx.act_dtype, partition=dispatch.partition,
                )
                prim_nm = patched.logical_outputs[0].name if patched.logical_outputs else "output"
                width_d = patched.logical_outputs[0].shape[-1] if patched.logical_outputs and len(patched.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
                recv_r = patched.logical_outputs[0].shape[0] if patched.logical_outputs else 1
                patched = _with_capacity_outputs(patched, mc2_cap, expand_ports=frozenset({prim_nm, "activation_scales"}))
                mat_d = replace(
                    patched.execution.matrix.value_or(MatrixExecutionDeclaration()),
                    matrix_capacity_rows=Slot.of(mc2_cap),
                    matrix_input_capacity_shape=Slot.of((dispatch.partition.local_allocated_tokens, width_d)),
                    matrix_output_capacity_shape=Slot.of((mc2_cap, width_d)),
                )
                route_d = replace(
                    patched.execution.moe.moe_route.value_or(MoeTransportGeometry()),
                    logical_rows=Slot.of(dispatch.partition.local_allocated_tokens),
                    physical_rows=Slot.of(mc2_cap),
                    top_k=Slot.of(top_k),
                    width=Slot.of(width_d),
                )
                nodes[idx] = replace(
                    patched,
                    execution=replace(
                        patched.execution,
                        matrix=Slot.of(mat_d),
                        token_work=replace(patched.execution.token_work, expected_rows=Slot.of(float(recv_r))),
                        moe=replace(patched.execution.moe, ffn_role=Slot.of("expert_dispatch"), moe_route=Slot.of(route_d)),
                    ),
                )
                if rctx.scenario.hardware.arch_family == "A5" and patched.data_deps:
                    _rename_node_primary_output(
                        nodes, patched.data_deps[0], "output", "payload",
                        allowed_kinds=frozenset({"rmsnorm", "add_rmsnorm", "layernorm", "normalization"}),
                    )
                    _rename_node_primary_output(
                        nodes, routing_ids.producer, "output", "weights",
                        allowed_kinds=frozenset({"moe_gating_topk"}),
                    )
            elif decision.mode in {"alltoall", "alltoallv", "ep_alltoall"}:
                patched_a2a = patch_ep_collective_node(
                    node, ep=ep, top_k=top_k, num_experts=eplb.logical_experts,
                    transport_kind=transport_by_mode[decision.mode], comm_stage="dispatch", ep_routing=dispatch.ep_routing,
                    scale_dtype=dispatch.dispatch_scale_dtype, scale_shape=dispatch.dispatch_scale_shape,
                    scale_bytes=dispatch.dispatch_scale_bytes, scale_group=dispatch.dispatch_scale_group,
                )
                nodes[idx] = replace(
                    patched_a2a,
                    execution=replace(patched_a2a.execution, moe=replace(patched_a2a.execution.moe, ffn_role=Slot.of("expert_dispatch"))),
                )
            elif dispatch.local_pack_spec is not None:
                nodes[idx] = replace(
                    node, quant=replace(node.quant, packed_layout=Slot.of("expert_grouped")),
                    ports=replace(node.ports, topk_ids_producer=Slot.of(NodeId(routing_ids.producer))),
                    execution=replace(
                        node.execution,
                        moe=replace(node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k), routing_realization=dispatch.ep_routing, ffn_role=Slot.of("expert_dispatch")),
                        kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(dispatch.local_pack_spec))),
                    ),
                )
        elif node.op_id == f"{ctx.prefix}.dispatch_capture_view":
            nodes[idx] = replace(
                node, semantic_kind="barrier", semantics=EMPTY_SLOT,
                ports=replace(node.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT, affine_realizations=()),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
            )
        elif node.op_id == pack_op_id and dispatch.local_pack_spec is not None:
            nodes[idx] = replace(
                node, quant=replace(node.quant, packed_layout=Slot.of("expert_grouped")),
                ports=replace(node.ports, topk_ids_producer=Slot.of(NodeId(routing_ids.producer))),
                execution=replace(
                    node.execution, moe=replace(node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k)),
                    kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(dispatch.local_pack_spec))),
                ),
            )
        elif (
            node.op_id == f"{ctx.prefix}.pack_quant"
            and dispatch.dispatch_quantized
            and dispatch.dispatch_scale_dtype != Slot.of(DTypeCode.FP8_E8M0)
            and dispatch.dispatch_scale_group > 0
            and node.logical_outputs
            and len(node.logical_outputs[0].shape) >= 2
            and dispatch.dispatch_scale_group < node.logical_outputs[0].shape[-1]
        ):
            nodes[idx] = replace(
                node,
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT)),
            )
        elif node.op_id == comb_op_id:
            if decision.mode == "mc2_staged" and dispatch.mc2_bundle is not None:
                patched_c = patch_mc2_staged_node(
                    node, ep=ep, ep_rank=ep_rank, top_k=top_k, num_experts=eplb.logical_experts,
                    native_sym=decision.mc2_combine_native, comm_stage="combine",
                    bundle=dispatch.mc2_bundle, act_dtype=rctx.act_dtype, partition=dispatch.partition,
                )
                width_c = patched_c.logical_outputs[0].shape[-1] if patched_c.logical_outputs and len(patched_c.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
                mat_c = replace(
                    patched_c.execution.matrix.value_or(MatrixExecutionDeclaration()),
                    matrix_input_capacity_shape=Slot.of((mc2_cap, width_c)),
                    matrix_output_capacity_shape=Slot.of((dispatch.partition.local_allocated_tokens, width_c)),
                )
                nodes[idx] = replace(patched_c, execution=replace(patched_c.execution, matrix=Slot.of(mat_c)))
            elif decision.mode in {"alltoall", "alltoallv", "ep_alltoall"}:
                nodes[idx] = patch_ep_collective_node(
                    node, ep=ep, top_k=top_k, num_experts=eplb.logical_experts,
                    transport_kind=transport_by_mode[decision.mode], comm_stage="combine", ep_routing=dispatch.ep_routing,
                )
            elif local_unpack_spec is not None and unpermute_op_id == comb_op_id:
                nodes[idx] = replace(
                    node, execution=replace(
                        node.execution, fusion=replace(node.execution.fusion, semantic_effects=("moe_weighted_unpermute",)),
                        kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(local_unpack_spec))),
                    ),
                )
        elif node.op_id == unpermute_op_id and local_unpack_spec is not None:
            nodes[idx] = replace(
                node, execution=replace(
                    node.execution, fusion=replace(node.execution.fusion, semantic_effects=("moe_weighted_unpermute",)),
                    kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(local_unpack_spec))),
                ),
            )
        elif reorder_op_id and node.op_id == reorder_op_id:
            r_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            r_width = node.logical_outputs[0].shape[-1] if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
            r_dt = node.logical_outputs[0].dtype if node.logical_outputs else rctx.act_dtype
            bindings = [PortBindingRecord(NodeId(disp_op_id), PortName("output"))]
            r_q = replace(node.quant, payload_dtype=Slot.of(r_dt), input_format=Slot.of(r_dt), output_format=Slot.of(r_dt))
            if dispatch.dispatch_quantized and dispatch.dispatch_scale_dtype.present:
                bindings.append(PortBindingRecord(NodeId(disp_op_id), PortName("activation_scales")))
                r_q = replace(
                    r_q,
                    activation_scale_format=Slot.of(parse_scale_format(dispatch.dispatch_scale_dtype.value.value)),
                    activation_scale_shape=Slot.of(dispatch.dispatch_scale_shape),
                    activation_scale_bytes=Slot.of(float(dispatch.dispatch_scale_bytes)),
                    activation_group_size=Slot.of(dispatch.dispatch_scale_group or r_width),
                )
            r_ops = OperandExecutionDeclaration(
                inverse_index_dtype=Slot.of(DTypeCode.INT32),
                inverse_index_bytes=Slot.of(r_rows * _INT32_BYTES),
                activation_scale_producer=Slot.of(NodeId(disp_op_id)) if dispatch.dispatch_quantized else EMPTY_SLOT,
            )
            nodes[idx] = replace(
                node,
                data_deps=(disp_op_id,),
                input_producers=(),
                quant=r_q,
                sharding=OpShardingContract(local_experts=Slot.of(eplb.local_physical_experts)),
                ports=replace(
                    node.ports,
                    payload_producer=Slot.of(NodeId(disp_op_id)),
                    input_bindings=Slot.of(tuple(bindings)),
                    tensor_inputs=(TensorGeometry(PortName("expert_ids"), Slot.of(DTypeCode.INT32), Slot.of((r_rows,))),),
                ),
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT),
                    moe=replace(node.execution.moe, ffn_role=Slot.of("receive_reorder")),
                    operands=Slot.of(r_ops),
                    token_work=replace(node.execution.token_work, payload_rows=Slot.of(r_rows), row_elements=Slot.of(r_width)),
                ),
            )
        elif unorder_op_id and node.op_id == unorder_op_id:
            u_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            u_width = node.logical_outputs[0].shape[-1] if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
            u_dt = node.logical_outputs[0].dtype if node.logical_outputs else rctx.act_dtype
            u_ops = OperandExecutionDeclaration(
                inverse_index_producer=Slot.of(NodeId(reorder_op_id)),
                inverse_index_dtype=Slot.of(DTypeCode.INT32),
                inverse_index_bytes=Slot.of(u_rows * _INT32_BYTES),
            )
            nodes[idx] = replace(
                node,
                data_deps=(expert_down_id, reorder_op_id),
                input_producers=(),
                quant=replace(node.quant, payload_dtype=Slot.of(u_dt), input_format=Slot.of(u_dt), output_format=Slot.of(u_dt)),
                sharding=OpShardingContract(local_experts=Slot.of(eplb.local_physical_experts)),
                ports=replace(
                    node.ports,
                    payload_producer=Slot.of(NodeId(expert_down_id)),
                    input_bindings=Slot.of((PortBindingRecord(NodeId(reorder_op_id), PortName("inverse_reorder_map")),)),
                ),
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT),
                    moe=replace(node.execution.moe, ffn_role=Slot.of("combine_unorder")),
                    operands=Slot.of(u_ops),
                    token_work=replace(node.execution.token_work, payload_rows=Slot.of(u_rows), row_elements=Slot.of(u_width)),
                ),
            )
        elif node.op_id in {expert_up_id, expert_down_id}:
            slot_kind: Literal["gate_up", "down"] = "gate_up" if node.op_id == expert_up_id else "down"
            moe_patch = replace(
                node.execution.moe, ffn_category=Slot.of("routed_expert"),
                num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                expert_slot_weight_kind=Slot.of(slot_kind),
                expected_active_experts=dispatch.expected_active_experts,
                routing_realization=EMPTY_SLOT if dispatch.expected_active_experts.present else (dispatch.ep_routing if ep > 1 else node.execution.moe.routing_realization),
                assignment_ledger=force_eplb_ledger if force_eplb_ledger.present else node.execution.moe.assignment_ledger,
            )
            ports_up, ops_up, q_up = node.ports, node.execution.operands, node.quant
            mat_decl = node.execution.matrix.value_or(MatrixExecutionDeclaration())
            low_up = replace(node.execution.lowering, matrix_weight_bank_groups=Slot.of(eplb.local_physical_experts))
            if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and node.logical_inputs and len(node.logical_inputs[0].shape) >= 2:
                m_dim, n_dim = node.logical_outputs[0].shape[0], node.logical_outputs[0].shape[-1]
                k_dim = node.logical_inputs[0].shape[-1]
                if not mat_decl.matrix_shape.present:
                    mat_decl = replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(True))
            if q_up.weight_layout == Slot.of("NZ") and not ports_up.layout_b.present:
                ports_up = replace(ports_up, layout_b=Slot.of("NZ"))
            if node.op_id == expert_up_id and dispatch.dispatch_quantized:
                prod = Slot.of(NodeId(reorder_op_id or disp_op_id))
                ports_up = replace(ports_up, input_bindings=EMPTY_SLOT, activation_producer=prod, payload_producer=prod)
                ops_up = Slot.of(replace(ops_up.value_or(OperandExecutionDeclaration()), activation_scale_producer=prod))
                sc_sh = dispatch.mc2_bundle.scale_shape if dispatch.mc2_bundle is not None else dispatch.dispatch_scale_shape
                sc_b = dispatch.mc2_bundle.scale_bytes if dispatch.mc2_bundle is not None else dispatch.dispatch_scale_bytes
                if sc_b:
                    q_up = replace(q_up, activation_scale_shape=Slot.of(sc_sh), activation_scale_bytes=Slot.of(float(sc_b)))
            if mc2_cap > 0 and node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and mc2_cap > node.logical_outputs[0].shape[0]:
                out_sh = node.logical_outputs[0].shape
                out_nm = node.logical_outputs[0].name
                in_k = node.logical_inputs[0].shape[-1] if node.logical_inputs and len(node.logical_inputs[0].shape) >= 2 else out_sh[-1]
                cap_node = _with_capacity_outputs(replace(node, ports=ports_up), mc2_cap, expand_ports=frozenset({out_nm}))
                ports_up = cap_node.ports
                mat_decl = replace(
                    mat_decl,
                    matrix_capacity_rows=Slot.of(mc2_cap),
                    matrix_input_capacity_shape=Slot.of((mc2_cap, in_k)),
                    matrix_output_capacity_shape=Slot.of((mc2_cap, out_sh[-1])),
                )
            data_deps_up = node.data_deps
            if decision.mode == "mc2_staged":
                if disp_op_id not in data_deps_up:
                    data_deps_up = (*data_deps_up, disp_op_id)
                ops_up = Slot.of(replace(
                    ops_up.value_or(OperandExecutionDeclaration()),
                    group_list_producer=Slot.of(NodeId(disp_op_id)),
                    group_list_dtype=Slot.of(DTypeCode.INT64),
                    group_list_shape=Slot.of((eplb.local_physical_experts,)),
                ))
            nodes[idx] = replace(node, data_deps=data_deps_up, ports=ports_up, quant=q_up, execution=replace(node.execution, lowering=low_up, moe=moe_patch, operands=ops_up, matrix=Slot.of(mat_decl)))
        elif mc2_cap > 0 and node.op_id in {expert_swiglu_id, expert_up_q_id, expert_down_q_id}:
            prim_nm = node.logical_outputs[0].name if node.logical_outputs else "output"
            exp_ports = (
                frozenset({prim_nm, "out", "y"})
                if node.semantic_kind == "dequant_swiglu_quant"
                else (
                    frozenset({prim_nm, "payload", "out", "y"})
                    if node.op_id == expert_down_q_id
                    else frozenset({prim_nm, "payload", "activation_scales", "out", "y"})
                )
            )
            nodes[idx] = _with_capacity_outputs(node, mc2_cap, expand_ports=exp_ports)
    if decision.mode == "allgather":
        _patch_allgather_nodes(nodes, ctx=ctx, dispatch=dispatch, top_k=top_k)


__all__ = (
    "ContractLinearMethod", "EplbSlotGeometry", "FfnQuantCategory", "LinearQuantPlan", "MoeDispatchArtifacts",
    "MoeTransportDecision", "MoeTransportMode", "ScaleFormat",
    "balanced_expert_rows", "build_ep_routing_realization", "build_matrix_quant_contract",
    "emit_moe_combine", "emit_moe_dispatch", "is_raw_eager_runtime", "megamoe_quant_contract", "patch_moe_transport_nodes",
    "plan_from_token", "resolve_eplb_slot_geometry", "resolve_linear_quant_plan",
    "resolve_moe_transport_decision", "resolve_router_dtypes", "scale_slot", "uses_moe_muls_add",
)
