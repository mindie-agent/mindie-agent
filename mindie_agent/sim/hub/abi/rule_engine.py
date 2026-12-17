# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declarative ABI rule evaluation engine and lazy structural trait view.

[Role]
  Evaluate strongly typed ``AbiRule`` phases (``pre_observed``, ``post_observed``,
  ``families``, ``moe``, ``grouped_moe``, ``qfa``, ``mla``, ``gdn_prefill``),
  ``ideal_rules``, and ``kernel_expansion_rules`` over typed ``AbiFactView``
  traits, plus collective quant-mode binding and pin selection.
[Invariants]
  Strictly Layer 3 acyclic; total static typing (zero ``Any``/``cast``/``getattr``);
  zero imperative family branching ladders in Python; deterministic precedence.
[Timeouts & Locks]
  Pure in-memory rule evaluation; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input nodes, plans, or snapshots.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import prod
from types import MappingProxyType

from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.sim.backends.abi_registry import mqsmla_heads_supported
from mindie_agent.sim.catalog.expert_slots import NGP18_REASON
from mindie_agent.sim.ir.bindings import DTypeCode, domain_id_text
from mindie_agent.sim.ir.domain_types import AbiPinBinding, StackBindingEntry
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, routed_activation_dtype
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.abi import AbiQueryKey, ProbedAbiEntry
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .spec_loader import (
    NEG_ABI_ID,
    SPEC,
    AbiRule,
    AbiSpecBundle,
    FactValue,
    PredNode,
    PredOp,
    PredValue,
    grouped_swiglu_abi,
)
from .types import (
    ARCH22,
    FLOAT16_DTYPES,
    LAUNCH_BY_BACKEND,
    MXFP4_DTYPES,
    MXFP8_DTYPES,
    NATIVE_MX_DTYPES,
    QFA_PROVIDER,
    AbiCallContext,
    AbiDescriptor,
    gdn_chunk64_supported,
    has_metadata_input,
)

_MEGAMOE_DISPATCH_QUANT_MX = 4
_MEGAMOE_DISPATCH_QUANT_INT8 = 2
_QFA_N2TGD_BUDGET = 80
_MLA_DIM, _MLA_ROPE, _MLA_PAGE = 512, 64, 128
_FLASH_MLA_HEADS = frozenset({8, 12, 64, 96})
_GDN_DIM = 128
_MC2_CAP, _MC2_A2_EP, _MC2_A2_EXPERTS = 256, 16, 24
_FUSED_MC2_A3_EP, _MEGAMOE_EP = 32, 64
_A3_MMV3_M, _A3_MMV3_K_WIDE, _A3_MMV3_K_NARROW, _A3_MMV3_N, _A3_WIDE_AIC = 64, 4096, 6144, 64, 24
_DCP_PACK_HD, _DCP_PACK_RPC, _DCP_SCAT_HD = 2048, 8, 512
_DCP_CORES: Mapping[str, int] = MappingProxyType({"A2": 48, "A3": 48, "A5": 64})
_EMB_ROW_B, _EMB_MIN_IDX, _EMB_MAX_E = 2048, 32, (1 << 31) - 1
_ERROR_MAP: Mapping[str, str] = MappingProxyType({"NGP18": NGP18_REASON})

CandidateOutcome = tuple[tuple[AbiDescriptor, ...], str]


def _gmoe_eligible(fv: "AbiFactView") -> bool:
    act, wt, wt_lay = fv.gmoe_triple()
    arch = fv.call.arch
    dtype_ok = (
        (act == "int8" and wt == "int8")
        or (act == "int8" and wt == "int4" and arch in ARCH22)
        or (arch == "A5" and any(act in grp and wt in grp for grp in (MXFP4_DTYPES, MXFP8_DTYPES)))
    )
    return dtype_ok and (fv.call.layout in {"NZ", "FRACTAL_NZ"} or wt_lay in {"NZ", "FRACTAL_NZ"})


def _gmoe_fused_impl(fv: "AbiFactView") -> str:
    fused = grouped_swiglu_abi(fv.call.arch, weight_dtype=fv.gmoe_triple()[1])
    return fused.implementation if fused is not None else ""


def _mla_geom(fv: "AbiFactView") -> bool:
    c, is_dsl = fv.call, bool(fv.get("mla_is_dsl"))
    valid_lay = c.layout in {"PA_BBND", "MIXED_FP8_FP4_544_320", "PACKED_LATENT", "ND"} if is_dsl else c.layout == "PACKED_LATENT"
    return (
        c.arch == "A5" and valid_lay and c.quant.activation_dtype in {"bf16", "bfloat16"}
        and c.source.kv_heads.value_or(1) == 1
        and c.op.logical_attrs.head_dim.value_or(_MLA_DIM) == _MLA_DIM
        and c.abi.rope_dim.value_or(_MLA_ROPE) == _MLA_ROPE and bool(fv.get("mqsmla_heads_ok"))
    )


def _mla_flash_ok(c: AbiCallContext) -> bool:
    h = c.op.logical_attrs.local_q_heads.value_or(0)
    return (
        c.arch == "A5" and c.layout in {"PA_BBND", "PA_BSND", "ND", "TND"}
        and c.quant.activation_dtype in FLOAT16_DTYPES and c.op.logical_attrs.kv_dtype.value_or(DTypeCode.BF16).value in FLOAT16_DTYPES
        and c.source.pcp.value_or(1) == 1 and h in _FLASH_MLA_HEADS and h * c.source.dcp.value_or(1) in _FLASH_MLA_HEADS
        and c.source.kv_lora_rank.value_or(_MLA_DIM) == _MLA_DIM and c.abi.rope_dim.value_or(_MLA_ROPE) == _MLA_ROPE
        and c.source.page_size.value_or(_MLA_PAGE) == _MLA_PAGE
        and not c.abi.windowed.value_or(False) and not c.abi.noncausal.value_or(False)
    )


def _a3_mmv3(c: AbiCallContext, q: AbiQueryKey | None) -> bool:
    if q is None or len(q.operands) != 2 or not q.outputs:
        return False
    a, b, out = q.operands[0], q.operands[1], q.outputs[0]
    m, k = (a.shape[1], a.shape[0]) if a.transposed and len(a.shape) == 2 else (a.shape[0], a.shape[1]) if len(a.shape) == 2 else (0, 0)
    return (
        a.dtype == b.dtype == out.dtype == "fp32" and a.layout == b.layout == "ND"
        and len(a.shape) == len(b.shape) == len(out.shape) == 2 and 0 < m <= _A3_MMV3_M
        and (k >= _A3_MMV3_K_WIDE if c.aic_count >= _A3_WIDE_AIC else k >= _A3_MMV3_K_NARROW and 0 < out.shape[1] <= _A3_MMV3_N)
    )


def _gdn_ok(c: AbiCallContext, q: AbiQueryKey | None) -> bool:
    act = next((p.dtype for p in q.operands if p.role == "query"), c.quant.activation_dtype) if q else c.quant.activation_dtype
    st = next((p.dtype for p in q.operands if p.role == "initial_state"), c.source.state_dtype.value_or("")) if q else c.source.state_dtype.value_or("")
    return act in {"bf16", "bfloat16"} and st in {"", "bf16", "bfloat16", "fp32"} and gdn_chunk64_supported(
        c.abi.local_k_heads.value_or(1), c.abi.local_v_heads.value_or(1), c.abi.key_dim.value_or(_GDN_DIM), c.abi.value_dim.value_or(_GDN_DIM),
    )


def _mega_ok(c: AbiCallContext) -> bool:
    ep = c.op.logical_attrs.ep.value_or(1)
    quant_ok = c.fused_mode != 3 or (
        (c.arch == "A3" and routed_activation_dtype(c.quant) == "int8")
        or (c.arch == "A5" and (routed_activation_dtype(c.quant) in MXFP4_DTYPES | MXFP8_DTYPES or c.quant.ffn_routed_weight in NATIVE_MX_DTYPES))
    )
    return (
        c.arch != "A2" and quant_ok and 1 < ep <= _MEGAMOE_EP and c.mc2_comm_alg != "hierarchy"
        and c.op.logical_attrs.megamoe_geometry_eligible.value_or(False) and not c.source.lora.value_or(False)
        and (c.op.role != "draft" or c.abi.draft_quant_supported.value_or(True))
    )


def _dcp_batched_pack_ok(fv: "AbiFactView") -> bool:
    cores = _DCP_CORES.get(fv.call.arch)
    return bool(
        fv.query and fv.query.operands and fv.query.outputs and fv.query.operands[0].dtype == "bf16"
        and cores is not None and len(s := fv.query.operands[0].shape) == 3
        and s[-1] <= _DCP_PACK_HD and s[0] * s[1] >= _DCP_PACK_RPC * cores
    )


def _local_q_heads(fv: "AbiFactView") -> int:
    return fv.call.op.logical_attrs.local_q_heads.value_or(0) or (
        fv.query.operands[0].shape[-2] if fv.query and fv.query.operands and len(fv.query.operands[0].shape) >= 3 else 0
    )


class AbiFactView:
    """Lazy cached typed trait snapshot over ``(AbiCallContext, AbiQueryKey | None)``."""

    __slots__ = ("_bound", "_cache", "_gmoe", "_kind", "_kind_raw", "_spec", "call", "query")

    def __init__(
        self, call: AbiCallContext, query: AbiQueryKey | None, spec: AbiSpecBundle = SPEC,
        *, bound: AbiDescriptor | None = None,
    ) -> None:
        self.call, self.query, self._spec, self._bound = call, query, spec, bound
        sk = call.op.semantic_kind
        self._kind_raw = mapped if (mapped := spec.kind_aliases.get(sk)) is not None else sk
        self._kind = self._kind_raw.removeprefix("mindie_sd_")
        self._cache: dict[str, FactValue] = {}
        self._gmoe: tuple[str, str, str] | None = None

    def gmoe_triple(self) -> tuple[str, str, str]:
        if self._gmoe is None:
            q = self.query
            if q is not None and len(q.operands) >= 2:
                p, m = q.operands[:2]
                self._gmoe = (
                    p.quant_mode if p.quant_mode in {"mx_fp4", "mx_fp8"} else p.dtype,
                    m.quant_mode if m.quant_mode in {"mx_fp4", "mx_fp8"} else m.dtype,
                    m.layout,
                )
            else:
                self._gmoe = (routed_activation_dtype(self.call.quant), self.call.quant.ffn_routed_weight, self.call.layout)
        return self._gmoe

    def get(self, name: str) -> FactValue:
        if name in self._cache:
            return self._cache[name]
        getter = _FACT_GETTERS.get(name)
        if getter is None:
            raise ModelingError(f"abi_unknown_fact:{name}")
        val = getter(self)
        self._cache[name] = val
        return val


_FACT_GETTERS: Mapping[str, Callable[[AbiFactView], FactValue]] = MappingProxyType({
    "arch": lambda fv: fv.call.arch,
    "semantic_kind": lambda fv: fv.call.op.semantic_kind,
    "kind": lambda fv: fv._kind,
    "kind_raw_alias": lambda fv: fv._kind_raw,
    "native_kind": lambda fv: fv.call.native_kind,
    "source_kernel": lambda fv: fv.call.source.kernel.value_or(""),
    "op_role": lambda fv: fv.call.op.role,
    "program_kind": lambda fv: fv.call.op.logical_attrs.program_kind.text_or(""),
    "group_axis": lambda fv: fv.call.group_axis,
    "decode": lambda fv: fv.call.decode,
    "combine": lambda fv: fv.call.combine,
    "swiglu_boundary": lambda fv: fv.call.swiglu_boundary.text_or(),
    "cache_kind": lambda fv: fv.call.op.logical_attrs.cache_kind.value_or("none"),
    "cache_store_kind": lambda fv: fv.call.op.logical_attrs.cache_store_kind.text_or(""),
    "ffn_role": lambda fv: fv.call.op.execution.moe.ffn_role.text_or(""),
    "hc_role": lambda fv: fv.call.op.execution.pointwise.hc_role.text_or(""),
    "hc_mult": lambda fv: fv.call.op.execution.pointwise.hc_mult.value_or(fv.call.op.logical_attrs.hc_mult.value_or(0)),
    "vocab_mask": lambda fv: fv.call.op.execution.pointwise.vocab_mask.value_or(False),
    "has_candidate_lengths_out": lambda fv: any(t.port.value == "candidate_lengths" for t in fv.call.op.ports.tensor_outputs),
    "key_dim": lambda fv: fv.call.abi.key_dim.value_or(fv.call.op.execution.recurrent.dk.value_or(0)),
    "rotary_dim": lambda fv: fv.call.abi.rotary_dim.value_or(fv.call.op.execution.attention.rotary_dim.value_or(0)),
    "region_csa": lambda fv: fv.call.abi.region_csa.value_or(False),
    "sp_source": lambda fv: fv.call.source.sp.value_or(False),
    "kv_plane_count": lambda fv: fv.call.op.logical_attrs.kv_plane_count.value_or(1),
    "fa_quant_mode": lambda fv: fv.call.op.logical_attrs.fa_quant_mode.text_or(""),
    "kv_dtype": lambda fv: fv.call.op.logical_attrs.kv_dtype.value_or(DTypeCode.BF16).value,
    "weight_dtype": lambda fv: fv.call.op.logical_attrs.weight_dtype.value.value if fv.call.op.logical_attrs.weight_dtype.present else "",
    "matrix_weight_dtype": lambda fv: fv.get("weight_dtype") or (fv.query.operands[1].dtype if fv.query and len(fv.query.operands) == 2 else ""),
    "routed_activation": lambda fv: routed_activation_dtype(fv.call.quant),
    "routed_weight": lambda fv: fv.call.quant.ffn_routed_weight,
    "linear_method": lambda fv: fv.call.source.linear_method.value_or(""),
    "layout": lambda fv: fv.call.layout,
    "activation_kind": lambda fv: fv.query.activation_kind if fv.query else fv.call.op.logical_attrs.activation_kind.text_or(""),
    "attrs_activation_kind": lambda fv: fv.call.op.logical_attrs.activation_kind.text_or(""),
    "materialization_reason": lambda fv: fv.call.op.logical_attrs.materialization_reason.text_or(""),
    "recurrent_kind": lambda fv: fv.call.abi.recurrent_attention_kind.text_or(""),
    "kda_caller": lambda fv: fv.call.abi.kda_caller.value.value if fv.call.abi.kda_caller.present else "",
    "mla_variant": lambda fv: fv.call.abi.mla_variant.text_or(""),
    "is_mla": lambda fv: fv.call.abi.is_mla.value_or(False),
    "paired_float_sfa": lambda fv: fv.call.abi.paired_float_sfa.value_or(False),
    "mrv2": lambda fv: fv.call.abi.mrv2.value_or(False),
    "fla_npu_available": lambda fv: fv.call.abi.fla_npu_available.value_or(True),
    "catlass_grouped_gemm": lambda fv: fv.call.abi.catlass_grouped_gemm.value_or(False),
    "native_norm_kind": lambda fv: domain_id_text(fv.call.abi.native_norm_kind),
    "feature_track": lambda fv: fv.call.feature_plan.value.feature_track if fv.call.feature_plan.present else "",
    "stack_id": lambda fv: fv.call.policy.stack_id,
    "has_cann_ops_transformer": lambda fv: "cann_ops_transformer" in fv.call.providers,
    "has_metadata_input": lambda fv: has_metadata_input(fv.call.op),
    "dcp_active": lambda fv: (
        fv.call.source.dcp.value_or(fv.call.op.sharding.dcp_degree.value_or(1)) > 1
        or (fv.query is not None and fv.query.dcp_size > 1)
    ),
    "norm_weight_offset": lambda fv: fv.call.norm_weight_offset,
    "norm_caller_weight_offset": lambda fv: fv.call.norm_caller_weight_offset,
    "vision_bias_width": lambda fv: fv.call.abi.vision_bias_width.value_or(0),
    "semantic_family": lambda fv: (
        domain_id_text(fv.call.source.semantic_family) or domain_id_text(fv.call.op.execution.lowering.semantic_family)
    ),
    "pcp_restore_idx": lambda fv: fv.call.abi.pcp_restore_idx.value_or(False),
    "kv_pointwise_kind": lambda fv: fv.call.op.logical_attrs.kv_pointwise_kind.value_or("cast_int8"),
    "packed_elements": lambda fv: fv.call.abi.packed_elements.value_or(0),
    "mxfp4_indexer_ports": lambda fv: fv.call.abi.mxfp4_indexer_ports.value_or(False),
    "dcp_int8_indexer_ports": lambda fv: fv.call.abi.dcp_int8_indexer_ports.value_or(False),
    "candidate_scores_dtype": lambda fv: fv.call.abi.candidate_scores_dtype.text_or(""),
    "native_quantize_and_scatter": lambda fv: fv.call.abi.native_quantize_and_scatter.value_or(False),
    "moe_transport_kind": lambda fv: fv.call.abi.moe_transport_kind.text_or(""),
    "native_tensor_view_kind": lambda fv: fv.call.abi.native_tensor_view_kind.text_or(""),
    "is_vector_neg": lambda fv: fv.call.native_kind in {NEG_ABI_ID, "Neg"} or (
        fv.call.op.semantic_kind in {"elementwise", "neg"} and fv.call.op.semantics.present
        and isinstance(v := fv.call.op.semantics.value, VectorSemantics) and len(v.terms) == 1 and v.terms[0].operation == "neg"
    ),
    "is_vector_semantics": lambda fv: fv.call.op.semantics.present and isinstance(fv.call.op.semantics.value, VectorSemantics),
    "is_vector_binary_add": lambda fv: (
        fv.call.op.semantics.present and isinstance(v := fv.call.op.semantics.value, VectorSemantics)
        and len(v.terms) == 1 and v.terms[0].kind == "binary" and v.terms[0].operation == "add"
        and len(v.terms[0].operands) == 2 and all(isinstance(o, str) for o in v.terms[0].operands)
    ),
    "is_vector_scalar_add": lambda fv: (
        fv.call.op.semantics.present and isinstance(v := fv.call.op.semantics.value, VectorSemantics)
        and len(v.terms) == 1 and v.terms[0].kind == "binary" and v.terms[0].operation == "add"
        and len(v.terms[0].operands) == 2 and any(not isinstance(o, str) for o in v.terms[0].operands)
    ),
    "is_gamma_shift": lambda fv: (
        fv.call.op.semantic_kind == "elementwise" and not fv.call.op.data_deps
        and (
            fv.call.op.quant.weight_offset.value_or(0.0) != 0.0
            or (fv.call.op.execution.lowering.native_source.present and fv.call.op.execution.lowering.native_source.value.name == "gamma_shift")
        )
    ),
    "engram_storage_mode_present": lambda fv: fv.call.op.execution.memory.storage_mode.present,
    "clipped_swiglu_match": lambda fv: bool(
        fv.call.op.semantics.present and isinstance(s := fv.call.op.semantics.value, NormPointwiseSemantics)
        and s.activation.kind == "clipped_swiglu" and fv.query and len(fv.query.operands) == len(fv.query.outputs) == 1
        and fv.query.operands[0].shape and fv.query.outputs[0].shape and fv.query.operands[0].shape[-1] == 2 * fv.query.outputs[0].shape[-1]
    ),
    "logical_in_count": lambda fv: len(fv.call.op.logical_inputs),
    "logical_out_count": lambda fv: len(fv.call.op.logical_outputs),
    "fused_mode": lambda fv: fv.call.fused_mode,
    "requested_fused_mode": lambda fv: fv.call.feature_plan.value.moe.enable_fused_mc2 if fv.call.feature_plan.present else fv.call.fused_mode,
    "moe_comm_method": lambda fv: fv.call.moe_comm_method,
    "ep": lambda fv: fv.call.op.logical_attrs.ep.value_or(1),
    "lora": lambda fv: fv.call.source.lora.value_or(False),
    "moe_custom_eligible": lambda fv: (
        fv.call.arch == "A3" and 1 < fv.call.op.logical_attrs.ep.value_or(1) <= _FUSED_MC2_A3_EP
        and not fv.call.source.lora.value_or(False) and fv.call.op.logical_attrs.megamoe_geometry_eligible.value_or(False)
    ),
    "moe_mega_eligible": lambda fv: _mega_ok(fv.call),
    "moe_mc2_eligible": lambda fv: fv.call.moe_comm_method in {"mc2", "always_mc2"} or (
        fv.call.op.logical_attrs.num_tokens.value_or(0) <= fv.call.abi.mc2_capacity.value_or(_MC2_CAP)
        and (fv.call.arch != "A2" or (
            fv.call.op.logical_attrs.ep.value_or(1) >= _MC2_A2_EP
            and fv.call.op.logical_attrs.num_experts.value_or(0) <= _MC2_A2_EXPERTS * fv.call.op.logical_attrs.ep.value_or(1)
        ))
    ),
    "moe_gather_fallback": lambda fv: fv.call.arch == "A2" or (fv.call.arch == "A5" and fv.call.op.logical_attrs.ep.value_or(1) <= fv.call.op.logical_attrs.top_k.value_or(1)),
    "moe_allgather_key": lambda fv: f"{int(fv.call.combine)}:{int(fv.call.feature_plan.value.parallel.sp_enabled if fv.call.feature_plan.present else fv.call.source.sp.value_or(False))}",
    "gmoe_has_arch": lambda fv: grouped_swiglu_abi(fv.call.arch, weight_dtype=fv.gmoe_triple()[1]) is not None,
    "gmoe_fused_impl": _gmoe_fused_impl,
    "gmoe_int4": lambda fv: fv.gmoe_triple()[0] == "int8" and fv.gmoe_triple()[1] == "int4" and fv.call.arch in ARCH22,
    "gmoe_eligible": _gmoe_eligible,
    "gmoe_swiglu_key": lambda fv: f"{fv.call.arch}:{'int4' if fv.call.arch in ARCH22 and fv.gmoe_triple()[1] == 'int4' else '*'}",
    "qfa_n2tgd": lambda fv: (
        sc.layout == "N2TGD" if (sc := next((p for p in fv.query.operands if p.role == "q_descale"), None) if fv.query else None)
        else 0 < fv.call.abi.local_gqa_ratio.value_or(0) * fv.call.abi.max_query_tokens.value_or(0) <= _QFA_N2TGD_BUDGET
    ),
    "has_qfa_provider": lambda fv: (fv.query is not None and fv.query.abi_id == QFA_PROVIDER) or "cann_ops_transformer" in fv.call.providers,
    "mla_is_dsl": lambda fv: (
        (fv.query is not None and fv.query.abi_id == fv._spec.desc("mqsmla_dsl").symbol)
        or fv.call.native_kind == fv._spec.desc("mqsmla_dsl").symbol or fv.call.layout == "MIXED_FP8_FP4_544_320"
    ),
    "mla_requires_mqsmla": lambda fv: bool(fv.get("mla_is_dsl")) or fv.call.op.semantic_kind == "mqsmla_attention" or (fv._kind == "dsa" and fv.call.layout == "PACKED_LATENT"),
    "mla_try_mqsmla": lambda fv: bool(fv.get("mla_requires_mqsmla")) or (
        fv.call.arch == "A5" and fv.call.layout == "PACKED_LATENT"
        and (fv.query is None or any(p.role in {"k", "ori_kv"} and p.dtype in {"fp8_e4m3", "fp8_e4m3fn"} for p in fv.query.operands))
    ),
    "mla_mqsmla_impl": lambda fv: fv._spec.desc("mqsmla_dsl" if bool(fv.get("mla_is_dsl")) else "mqsmla").implementation,
    "mla_mqsmla_geom_ok": _mla_geom,
    "mla_flash_eligible": lambda fv: _mla_flash_ok(fv.call),
    "gdn_chunk64_ok": lambda fv: _gdn_ok(fv.call, fv.query),
    "gdn_state_dtype": lambda fv: next((p.dtype for p in fv.query.operands if p.role == "initial_state"), fv.call.source.state_dtype.value_or("")) if fv.query else fv.call.source.state_dtype.value_or(""),
    "gdn_prefill_impl": lambda fv: fv._spec.gdn_prefill[fv.call.arch].implementation,
    "prefix_tokens": lambda fv: fv.call.abi.prefix_tokens.value_or(0),
    "local_q_heads": _local_q_heads,
    "mqsmla_heads_ok": lambda fv: mqsmla_heads_supported(_local_q_heads(fv)),
    "a3_fp32_mmv3": lambda fv: _a3_mmv3(fv.call, fv.query),
    "packed_fp8_indexer": lambda fv: bool(
        fv.query and len(fv.query.operands) == 3 and fv.query.outputs and fv.query.operands[0].dtype == fv.query.operands[2].dtype == "fp8_e4m3fn"
        and fv.query.operands[1].dtype == "fp32" and fv.query.outputs[0].dtype == "int32"
        and len(fv.query.operands[0].shape) == len(fv.query.operands[2].shape) == 2
        and fv.query.operands[2].shape[1] == fv.query.operands[0].shape[1] + dtype_bytes("fp32")
    ),
    "dcp_batched_pack_ok": _dcp_batched_pack_ok,
    "dcp_head_scatter_ok": lambda fv: bool(
        fv.query and fv.query.outputs and fv.call.arch in {"A3", "A5"} and fv.query.outputs[0].dtype == "bf16"
        and len(fv.query.outputs[0].shape) == 3 and fv.query.outputs[0].shape[-1] <= _DCP_SCAT_HD
    ),
    "norm_quant_residual": lambda fv: (
        sum(p.role not in {"gamma", "weight"} for p in fv.query.operands) > 1 if fv.query
        else fv._kind == "add_rmsnorm_quant" or len(fv.call.op.logical_inputs) > 1
    ),
    "norm_quant_mx": lambda fv: fv.call.source.output_format.value_or(fv.query.outputs[0].dtype if fv.query and fv.query.outputs else "") in MXFP4_DTYPES | MXFP8_DTYPES | {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn"},
    "activation_group_size": lambda fv: fv.call.source.activation_group_size.value_or(0),
    "activation_group_lt_out_last": lambda fv: bool(fv.query and fv.query.outputs and fv.query.outputs[0].shape and 0 < fv.call.source.activation_group_size.value_or(0) < fv.query.outputs[0].shape[-1]),
    "region_summary_phase": lambda fv: "verify" if fv.call.op.role == "verify" else "decode" if fv.call.decode else "prefill",
    "has_query": lambda fv: fv.query is not None,
    "q_abi_id": lambda fv: fv.query.abi_id if fv.query else "",
    "q_motif": lambda fv: fv.query.graph_motif if fv.query else "",
    "q_mla_variant": lambda fv: fv.query.mla_variant if fv.query else "",
    "q_world_size": lambda fv: fv.query.world_size if fv.query else 0,
    "q_dcp_size": lambda fv: fv.query.dcp_size if fv.query else 0,
    "q_kv_cache_dtype": lambda fv: fv.query.kv_cache_dtype if fv.query else "",
    "q_has_kpool": lambda fv: fv.query.has_kpool_indexer if fv.query else False,
    "q_in_count": lambda fv: len(fv.query.operands) if fv.query else 0,
    "q_out_count": lambda fv: len(fv.query.outputs) if fv.query else 0,
    "q_in0_role": lambda fv: fv.query.operands[0].role if fv.query and fv.query.operands else "",
    "q_in0_dtype": lambda fv: fv.query.operands[0].dtype if fv.query and fv.query.operands else "",
    "q_in_last_dtype": lambda fv: fv.query.operands[-1].dtype if fv.query and fv.query.operands else "",
    "q_in1_layout": lambda fv: fv.query.operands[1].layout if fv.query and len(fv.query.operands) >= 2 else "",
    "q_out0_dtype": lambda fv: fv.query.outputs[0].dtype if fv.query and fv.query.outputs else "",
    "q_out0_last_dim": lambda fv: fv.query.outputs[0].shape[-1] if fv.query and fv.query.outputs and fv.query.outputs[0].shape else 0,
    "q_out_dtypes": lambda fv: tuple(p.dtype for p in fv.query.outputs) if fv.query else (),
    "q_in_all_nd": lambda fv: bool(fv.query and all(p.layout == "ND" for p in fv.query.operands)),
    "q_in_all_fp16": lambda fv: bool(fv.query and all(p.dtype in FLOAT16_DTYPES for p in fv.query.operands)),
    "q_in_all_3d_nd": lambda fv: bool(fv.query and len(fv.query.operands) == 2 and all(len(p.shape) >= 3 and p.layout == "ND" for p in fv.query.operands)),
    "q_out_all_int8_panz": lambda fv: bool(fv.query and len(fv.query.outputs) == 2 and all(p.dtype == "int8" and p.layout == "PA_NZ" for p in fv.query.outputs)),
    "q_in_dtypes_match_out0": lambda fv: bool(fv.query and fv.query.outputs and all(p.dtype == fv.query.outputs[0].dtype for p in fv.query.operands)),
    "q_in0_ne_out0_dtype": lambda fv: bool(fv.query and fv.query.operands and fv.query.outputs and fv.query.operands[0].dtype != fv.query.outputs[0].dtype),
    "q_in01_key_value_bf16": lambda fv: bool(fv.query and len(fv.query.operands) >= 2 and (fv.query.operands[0].role, fv.query.operands[1].role) == ("key", "value") and fv.query.operands[0].dtype == fv.query.operands[1].dtype == "bf16"),
    "q_in01_key_cache_slot": lambda fv: bool(fv.query and len(fv.query.operands) == 3 and (fv.query.operands[0].role, fv.query.operands[1].role) == ("key_cache", "slot_mapping")),
    "q_in01_int8": lambda fv: bool(fv.query and len(fv.query.operands) >= 2 and fv.query.operands[0].dtype == fv.query.operands[1].dtype == "int8"),
    "q_in03_mxfp4": lambda fv: bool(fv.query and len(fv.query.operands) == 5 and fv.query.operands[0].dtype in MXFP4_DTYPES and fv.query.operands[3].dtype in MXFP4_DTYPES),
    "bound_impl": lambda fv: fv._bound.implementation if fv._bound else "",
    "bound_symbol": lambda fv: fv._bound.symbol if fv._bound else "",
    "embedding_uses_gather": lambda fv: bool(
        fv.query and len(fv.query.operands) >= 2 and fv.query.operands[0].shape and (
            (fv.query.operands[0].shape[-1] * dtype_bytes(fv.query.operands[0].dtype) >= _EMB_ROW_B and prod(fv.query.operands[1].shape) >= _EMB_MIN_IDX)
            or max(prod(fv.query.operands[0].shape), prod(fv.query.operands[1].shape) * fv.query.operands[0].shape[-1]) > _EMB_MAX_E
        )
    ),
})

_TMPL_KEYS = ("local_q_heads", "fa_quant_mode", "matrix_weight_dtype", "fused_mode", "gmoe_fused_impl", "mla_mqsmla_impl", "gdn_prefill_impl")


def _eval_cmp(op: PredOp, lhs: FactValue, rhs: PredValue) -> bool:
    match (op, lhs, rhs):
        case ("eq", _, _):
            return lhs == rhs
        case ("ne", _, _):
            return lhs != rhs
        case ("in" | "not_in", _, _):
            hit = isinstance(rhs, frozenset) and lhs in rhs
            return hit if op == "in" else not hit
        case ("startswith", str() as a, str() as b):
            return a.startswith(b)
        case ("endswith", str() as a, str() as b):
            return a.endswith(b)
        case ("truthy", _, _):
            return bool(lhs)
        case ("falsy", _, _):
            return not lhs
        case ("gt" | "ge" | "lt" | "le", int() | float() as a, int() | float() as b) if type(a) is not bool and type(b) is not bool:
            return a > b if op == "gt" else a >= b if op == "ge" else a < b if op == "lt" else a <= b
        case _:
            return False


def eval_pred(pred: PredNode, fv: AbiFactView, matched_id: str = "") -> bool:
    """Evaluate a compiled declarative ``PredNode`` tree over ``AbiFactView``."""
    match pred.kind:
        case "all":
            return all(eval_pred(child, fv, matched_id) for child in pred.children)
        case "any":
            return any(eval_pred(child, fv, matched_id) for child in pred.children)
        case "not":
            return not eval_pred(pred.children[0], fv, matched_id)
        case "cmp":
            return _eval_cmp(pred.op, matched_id if pred.fact == "_matched_id" else fv.get(pred.fact), pred.val)


def _select_recurrent_stage(fv: AbiFactView, stage: str) -> CandidateOutcome | None:
    spec = fv._spec
    if stage == "recurrent_output" and fv.call.abi.recurrent_attention_kind.text_or("") == "gdn":
        return (spec.desc("gdn_output"),), ""
    symbols = spec.recurrent_stages.get(stage)
    if symbols is None:
        return None
    rk = fv.call.abi.recurrent_attention_kind.text_or("")
    if len(symbols) > 1 and rk in {"kda", "gdn"}:
        symbols = (symbols[0 if rk == "kda" else 1],)
    cands = tuple(AbiDescriptor(s, s, "triton") for s in symbols)
    return (cands + (spec.tables["static_kinds"]["triangular_solve"],), "") if stage == "triangular_solve" else (cands, "")


def _delegate_mc2_protocol(fv: AbiFactView) -> CandidateOutcome | None:
    for stage in ("dispatch", "combine"):
        native = fv._spec.mc2.get((fv.call.arch, stage))
        for abi in ((native,) if native is not None else (fv._spec.mc2["A3", stage], fv._spec.mc2["A5", stage])):
            if fv.call.native_kind == abi.symbol.removeprefix(CANN_CALL_NAMESPACE):
                return (abi,), ""
    return None


_DELEGATES: Mapping[str, Callable[[AbiFactView], CandidateOutcome | None]] = MappingProxyType({
    "mc2_protocol": _delegate_mc2_protocol,
    "kind_recurrent_stage": lambda fv: _select_recurrent_stage(fv, fv._kind.rstrip("0123456789")),
    "wy_transform_stage": lambda fv: _select_recurrent_stage(fv, "wy_transform"),
    "chunk_products_stage": lambda fv: _select_recurrent_stage(fv, "chunk_products"),
})


def _run_rule_list(rules: Sequence[AbiRule], fv: AbiFactView) -> CandidateOutcome | None:
    spec = fv._spec
    for rule in rules:
        if rule.when is not None and not eval_pred(rule.when, fv):
            continue
        if rule.raise_error:
            msg = mapped if (mapped := _ERROR_MAP.get(rule.raise_error)) is not None else rule.raise_error
            raise ModelingError(msg)
        if rule.run_phase:
            if (res := _run_rule_list(spec.candidate_rules[rule.run_phase], fv)) is not None:
                return res
        elif rule.emit:
            return tuple(spec.desc(did) for did in rule.emit), rule.reject_note
        elif rule.lookup is not None and rule.emit_with_lookup:
            hit = spec.tables[rule.lookup.table].get(str(fv.get(rule.lookup.fact)))
            prefix = tuple(spec.desc(did) for did in rule.lookup.prefix)
            return (*prefix, *((hit,) if hit is not None else ())), ""
        elif rule.reject:
            tmpl = rule.reject
            return (), tmpl.format(**{k: fv.get(k) for k in _TMPL_KEYS if f"{{{k}}}" in tmpl})
        elif rule.lookup is not None:
            hit = spec.tables[rule.lookup.table].get(str(fv.get(rule.lookup.fact)))
            if hit is not None and (
                rule.guard_not is None
                or not eval_pred(rule.guard_not, fv, next((k for k, v in spec.descriptors.items() if v == hit), ""))
            ):
                return (hit,), ""
        elif rule.delegate and (res := _DELEGATES[rule.delegate](fv)) is not None:
            return res
    return None


def select_candidates(
    call: AbiCallContext, query_binding: Slot[AbiQueryKey], *, spec: AbiSpecBundle = SPEC,
) -> CandidateOutcome:
    """Evaluate ordered declarative ABI candidate rules for one logical operator call."""
    fv = AbiFactView(call, query_binding.value if query_binding.present else None, spec)
    for phase in ("pre_observed", "post_observed", "families"):
        by_kind, fallback = spec.indexed_rules[phase]
        hit = by_kind.get(fv._kind)
        if (result := _run_rule_list(hit if hit is not None else fallback, fv)) is not None:
            return result
    return (), ""


def select_ideal_primitive(call: AbiCallContext, query: AbiQueryKey | None, *, spec: AbiSpecBundle = SPEC) -> AbiDescriptor | None:
    """Evaluate declarative ideal-target hardware primitive rules."""
    fv = AbiFactView(call, query, spec)
    by_raw, fallback = spec.ideal_indexed
    hit = by_raw.get(fv._kind_raw)
    result = _run_rule_list(hit if hit is not None else fallback, fv)
    return result[0][0] if result and result[0] else None


def resolve_kernel_expansion(abi: AbiDescriptor, call: AbiCallContext, query: AbiQueryKey | None, *, spec: AbiSpecBundle = SPEC) -> tuple[str, ...] | None:
    """Evaluate declarative kernel-expansion override rules."""
    fv = AbiFactView(call, query, spec, bound=abi)
    return next((r.expansion for r in spec.kernel_expansion_rules if eval_pred(r.when, fv)), None)


def apply_comm_modes(call: AbiCallContext, binding: ResolvedAbiCapability) -> ResolvedAbiCapability:
    name = binding.implementation_id
    if name in {SPEC.desc("mega").implementation, SPEC.desc("fused_mc2").implementation}:
        return replace(binding, fused_mc2_mode=call.fused_mode)
    if not name.startswith("mc2_") and name not in {"alltoallv", "moe_transport_alltoallv"}:
        return binding
    act = call.abi.gate_up_activation.text_or(call.quant.activation_dtype)
    model_mode = call.abi.model_comm_quant_mode.value_or(0)
    if not call.combine and name.startswith("mc2_"):
        quantize = call.abi.dispatch_with_quant.value_or(act not in FLOAT16_DTYPES)
        model_mode = (_MEGAMOE_DISPATCH_QUANT_MX if call.arch == "A5" and act in MXFP4_DTYPES | MXFP8_DTYPES else _MEGAMOE_DISPATCH_QUANT_INT8) if quantize else 0
    elif call.combine and name.startswith("mc2_") and not call.abi.model_comm_quant_mode.present:
        model_mode = _MEGAMOE_DISPATCH_QUANT_MX if call.arch == "A5" and act in MXFP8_DTYPES and call.abi.mx_scale_alg.text_or("") != "ceil" else 0
    mode = call.abi.comm_quant_mode_override.value_or(call.op.logical_attrs.comm_quant_mode.value_or(model_mode))
    return replace(binding, comm_quant_mode=Slot.of(mode), mc2_comm_alg=call.mc2_comm_alg if name.startswith("mc2_") else "default")


def binding_for(entries: Sequence[AbiPinBinding | StackBindingEntry], op: LogicalOpNode) -> Slot[str]:
    pins = {e.selector: (e.abi_id if isinstance(e, AbiPinBinding) else e.implementation).value for e in entries}
    return next((Slot.of(pins[k]) for k in (op.op_id, op.semantic_kind, f"lowerings.{op.semantic_kind}") if k in pins), Slot())


def select_pin(candidates: tuple[AbiDescriptor, ...], pin: str, rows_for: Callable[[str], tuple[ProbedAbiEntry, ...]]) -> AbiDescriptor | None:
    exact: AbiDescriptor | None = next((i for i in candidates if pin in {i.symbol, i.cann_entry} or any(pin in (r.abi_id, r.symbol_or_kernel) for r in rows_for(i.symbol))), None)
    if exact is not None:
        return exact
    return next((i for i in candidates if pin == i.implementation), None)


def catalog_candidate(symbol: str, rows: tuple[ProbedAbiEntry, ...], *, spec: AbiSpecBundle = SPEC) -> Slot[AbiDescriptor]:
    if not rows:
        return Slot()
    raw_id = rows[0].abi_id
    impl = mapped if (mapped := spec.catalog_aliases.get(raw_id)) is not None else raw_id
    return Slot.of(AbiDescriptor(impl, symbol, launch)) if impl in spec.catalog_implementations and (launch := LAUNCH_BY_BACKEND.get(rows[0].backend_kind)) else Slot()
