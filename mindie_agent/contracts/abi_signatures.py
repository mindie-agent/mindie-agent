# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical ABI tensor-slot and attribute signature SSOT across 10 Ascend ecosystems.

[Role]
  Serve as the single pure-stdlib signature truth table (``AbiSignatureTemplate``)
  for ``cann_aclnn``, ``torch_npu``, ``vllm_ascend_csrc``, ``triton``, ``tilelang``,
  ``pto``, ``catlass``, ``fla_npu``, ``hccl``, and ``ascendc`` operators.
  Organized into modular per-ecosystem builders and ``AbiSignatureRegistry`` so
  downstream family/ecosystem packs can register independently without monolithic
  merge conflicts.

[Invariants]
  * Pure stdlib + relative ``.abi_invocation`` imports; zero JSON/filesystem I/O at
    runtime, zero device context, zero fuzzy-prefix guessing on unknown symbols.
  * Execution-core tokens (``AI_CORE``, ``AI_VECTOR_CORE``, ``MIX_AIC``,
    ``MIX_AIV``, ``AI_CPU``, ``HCCL``) are explicitly rejected as operator identities.
  * Every ``CallsiteFixedAttr`` carries a non-empty pinned ``source_ref`` citation.
  * Parity tests assert exact slot-order alignment with
    ``profiler/data/ascend_op_abi_registry.json`` and complete coverage of
    ``sim/_data/abi/cann_abi_matrix_{a2,a3,a5}.json``.

[Timeouts & Locks]
  Pure in-memory template indexing; no waits, timers, or locks.

[Side-Effect Policy]
  No filesystem I/O or global runtime side effects beyond immutable registry assembly.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from .abi_invocation import (
    AbiAttrKind,
    AbiEcosystem,
    AbiScalarValue,
    validate_attr_value,
)

EXECUTION_CORE_NAMES: frozenset[str] = frozenset(
    {
        "AI_CORE",
        "AI_VECTOR_CORE",
        "MIX_AIC",
        "MIX_AIV",
        "AI_CPU",
        "HCCL",
        "AIVKERNEL",
        "AIV_KERNEL",
        "AICORE",
    }
)

_HCCL_COLLECTIVE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("hcom_allreduce_", "HcclAllReduce"),
    ("hcom_allgather_", "HcclAllGather"),
    ("hcom_reducescatter_", "HcclReduceScatter"),
    ("hcom_alltoallv_", "HcclAlltoAllV"),
    ("hcom_alltoall_", "HcclAlltoAll"),
)


@dataclass(frozen=True, slots=True)
class AbiSlotTemplate:
    """Declared C-ABI or kernel-level input/output tensor slot."""

    name: str
    c_name: str
    direction: Literal["input", "output"]
    role: str
    optional: bool = False
    is_list: bool = False
    undefined_means_null: bool = False


@dataclass(frozen=True, slots=True)
class AbiAttrTemplate:
    """Declared scalar or array ABI attribute."""

    name: str
    value_kind: AbiAttrKind
    required: bool = False


@dataclass(frozen=True, slots=True)
class CallsiteFixedAttr:
    """Framework-pinned callsite attribute grounded by an upstream source citation."""

    framework: str
    attr_name: str
    value: AbiScalarValue
    value_kind: AbiAttrKind
    source_ref: str
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.framework or not self.framework.strip():
            raise ValueError("CallsiteFixedAttr.framework must be non-empty")
        if not self.attr_name or not self.attr_name.strip():
            raise ValueError("CallsiteFixedAttr.attr_name must be non-empty")
        if not self.source_ref or not self.source_ref.strip():
            raise ValueError(
                f"CallsiteFixedAttr {self.framework}:{self.attr_name} requires pinned source_ref"
            )
        if self.value is None:
            raise ValueError(
                f"CallsiteFixedAttr {self.framework}:{self.attr_name} cannot have value=None"
            )
        validate_attr_value(self.attr_name, self.value_kind, self.value)


@dataclass(frozen=True, slots=True)
class AbiArityVariant:
    """Explicit multi-arity signature projection for known wrapper/native variants."""

    input_count: int
    output_count: int | None
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True, slots=True)
class AbiSignatureTemplate:
    """Canonical operator ABI template across tensor slots, attrs, and callsite anchors."""

    abi_id: str
    family: str
    ecosystem: AbiEcosystem
    aliases: tuple[str, ...] = ()
    inputs: tuple[AbiSlotTemplate, ...] = ()
    outputs: tuple[AbiSlotTemplate, ...] = ()
    attrs: tuple[AbiAttrTemplate, ...] = ()
    arity_variants: tuple[AbiArityVariant, ...] = ()
    callsite_fixed_attrs: tuple[CallsiteFixedAttr, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        in_names = [slot.name for slot in self.inputs]
        if len(in_names) != len(set(in_names)):
            raise ValueError(f"{self.abi_id}: duplicate input slot names")
        out_names = [slot.name for slot in self.outputs]
        if len(out_names) != len(set(out_names)):
            raise ValueError(f"{self.abi_id}: duplicate output slot names")
        attr_names = [attr.name for attr in self.attrs]
        if len(attr_names) != len(set(attr_names)):
            raise ValueError(f"{self.abi_id}: duplicate attr names")
        in_set = set(in_names)
        out_set = set(out_names)
        for variant in self.arity_variants:
            bad_in = [name for name in variant.input_names if name not in in_set]
            if bad_in:
                raise ValueError(
                    f"{self.abi_id}: arity_variant {variant.note!r} references unknown input slots {bad_in!r}"
                )
            bad_out = [name for name in variant.output_names if name not in out_set]
            if bad_out:
                raise ValueError(
                    f"{self.abi_id}: arity_variant {variant.note!r} references unknown output slots {bad_out!r}"
                )

    def callsite_attrs_for(self, framework: str | None) -> tuple[CallsiteFixedAttr, ...]:
        """Return pinned callsite attrs matching ``framework`` (normalized case/separators)."""
        if not framework:
            return ()
        target = _norm_framework(framework)
        return tuple(
            item
            for item in self.callsite_fixed_attrs
            if _norm_framework(item.framework) == target
        )

    def input_slots_for_arity(
        self, input_count: int, output_count: int | None = None
    ) -> tuple[AbiSlotTemplate, ...]:
        """Select explicit multi-arity slot slice when declared, else full ordered slots."""
        if not self.arity_variants:
            return self.inputs
        by_name = {slot.name: slot for slot in self.inputs}
        for variant in self.arity_variants:
            if variant.input_count == input_count and (
                variant.output_count is None
                or output_count is None
                or variant.output_count == output_count
            ):
                return tuple(by_name[name] for name in variant.input_names if name in by_name)
        return self.inputs

    def output_slots_for_arity(
        self, input_count: int, output_count: int | None = None
    ) -> tuple[AbiSlotTemplate, ...]:
        """Select explicit multi-arity output slot slice when declared, else full outputs."""
        if not self.arity_variants:
            return self.outputs
        by_name = {slot.name: slot for slot in self.outputs}
        for variant in self.arity_variants:
            if variant.input_count == input_count and (
                variant.output_count is None
                or output_count is None
                or variant.output_count == output_count
            ):
                if variant.output_names:
                    return tuple(by_name[name] for name in variant.output_names if name in by_name)
        return self.outputs


def _norm_framework(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _norm_symbol_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def _in(
    name: str,
    role: str = "activation",
    *,
    c_name: str = "",
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name=name,
        c_name=c_name or name,
        direction="input",
        role=role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=undefined_means_null or (optional and not is_list),
    )


def _out(
    name: str,
    role: str = "activation",
    *,
    c_name: str = "",
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name=name,
        c_name=c_name or name,
        direction="output",
        role=role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=undefined_means_null or (optional and not is_list),
    )


def _attr(
    name: str, value_kind: AbiAttrKind = "int", *, required: bool = False
) -> AbiAttrTemplate:
    return AbiAttrTemplate(name=name, value_kind=value_kind, required=required)


def _fixed(
    framework: str,
    attr_name: str,
    value: AbiScalarValue,
    value_kind: AbiAttrKind,
    source_ref: str,
    notes: str = "",
) -> CallsiteFixedAttr:
    return CallsiteFixedAttr(
        framework=framework,
        attr_name=attr_name,
        value=value,
        value_kind=value_kind,
        source_ref=source_ref,
        notes=notes,
    )


class AbiSignatureRegistry:
    """Immutable-interface lookup index over registered ``AbiSignatureTemplate`` specs."""

    def __init__(self, templates: Iterable[AbiSignatureTemplate]) -> None:
        by_id: dict[str, AbiSignatureTemplate] = {}
        exact_index: dict[str, AbiSignatureTemplate] = {}
        norm_index: dict[str, AbiSignatureTemplate] = {}
        for tmpl in templates:
            if tmpl.abi_id in by_id:
                raise ValueError(f"Duplicate abi_id registered: {tmpl.abi_id!r}")
            by_id[tmpl.abi_id] = tmpl
            for key in (tmpl.abi_id, *tmpl.aliases):
                if not key:
                    continue
                exact_index.setdefault(key.lower(), tmpl)
                norm = _norm_symbol_key(key)
                if norm:
                    norm_index.setdefault(norm, tmpl)
        self._by_id = by_id
        self._exact_index = exact_index
        self._norm_index = norm_index

    def get(self, abi_id: str) -> AbiSignatureTemplate | None:
        return self._by_id.get(abi_id)

    def all_templates(self) -> tuple[AbiSignatureTemplate, ...]:
        return tuple(self._by_id.values())

    def with_templates(self, extra: Iterable[AbiSignatureTemplate]) -> AbiSignatureRegistry:
        """Return a new registry combining current templates with ``extra``."""
        merged = dict(self._by_id)
        for tmpl in extra:
            merged[tmpl.abi_id] = tmpl
        return AbiSignatureRegistry(merged.values())

    def _lookup_exact(self, candidate: str) -> AbiSignatureTemplate | None:
        text = candidate.strip()
        if not text:
            return None
        if text.upper() in EXECUTION_CORE_NAMES:
            return None
        hit = self._exact_index.get(text.lower())
        if hit is not None:
            return hit
        norm = _norm_symbol_key(text)
        if norm:
            return self._norm_index.get(norm)
        return None

    def resolve(
        self,
        op_type: str | None = None,
        name: str | None = None,
        task_type: str | None = None,
    ) -> AbiSignatureTemplate | None:
        """Resolve captured ``(op_type, name, task_type)`` via exact + alias matching only."""
        candidates: list[str] = []
        for raw in (name, op_type, task_type):
            if not raw:
                continue
            text = raw.strip()
            if not text or text.upper() in EXECUTION_CORE_NAMES:
                continue
            candidates.append(text)
            if "_" in text:
                head = text.split("_", 1)[0]
                if head.lower().startswith("aclnn"):
                    candidates.append(head)
            low = text.lower()
            for prefix, target_id in _HCCL_COLLECTIVE_PREFIXES:
                if low.startswith(prefix) or low == prefix.rstrip("_"):
                    candidates.append(target_id)
        for cand in candidates:
            hit = self._lookup_exact(cand)
            if hit is not None:
                return hit
        return None


def _cann_aclnn_matrix_and_moe_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="aclnnMatmul",
            family="matrix",
            ecosystem="cann_aclnn",
            aliases=("Matmul", "MatMul", "MatMulV2", "MatMulV3", "torch.matmul", "aclnnMatmulWeightNz"),
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(
                _attr("m"),
                _attr("n"),
                _attr("k"),
                _attr("transpose_a", "bool"),
                _attr("transpose_b", "bool", required=True),
                _attr("dtype_a", "str"),
                _attr("dtype_b", "str"),
                _attr("output_dtype", "str"),
                _attr("cube_math_type"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnTransposeBatchMatMul",
            family="matrix",
            ecosystem="cann_aclnn",
            aliases=("TransposeBatchMatMul",),
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(
                _attr("m"),
                _attr("n"),
                _attr("k"),
                _attr("transpose_a", "bool"),
                _attr("transpose_b", "bool", required=True),
                _attr("dtype_a", "str"),
                _attr("dtype_b", "str"),
                _attr("output_dtype", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnQuantMatmulV4",
            family="matrix",
            ecosystem="cann_aclnn",
            aliases=(
                "aclnnQuantMatmulV5",
                "QuantBatchMatmulV4",
                "aclnnQuantMatmulWeightNz",
                "WeightQuantBatchMatmulV2",
                "aclnnWeightQuantBatchMatmulV2",
            ),
            inputs=(
                _in("x1"),
                _in("x2"),
                _in("scale", "scale"),
                _in("offset", "scale", optional=True),
                _in("pertoken_scale", "scale", c_name="pertokenScale", optional=True),
                _in("bias", optional=True),
            ),
            outputs=(_out("out"),),
            attrs=(
                _attr("m"),
                _attr("n"),
                _attr("k"),
                _attr("transpose_a", "bool"),
                _attr("transpose_b", "bool", required=True),
                _attr("quant_mode", "str", required=True),
                _attr("group_size"),
                _attr("has_bias", "bool"),
                _attr("has_offset", "bool"),
                _attr("dtype_a", "str"),
                _attr("dtype_b", "str"),
                _attr("output_dtype", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnGroupedMatmulV4",
            family="grouped_moe",
            ecosystem="cann_aclnn",
            aliases=("aclnnGroupedMatmul", "GroupedMatmulV4", "GroupedMatmul", "npu_grouped_matmul"),
            inputs=(
                _in("x", is_list=True),
                _in("weight", "weight", is_list=True),
                _in("bias", c_name="biasOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("scale", "scale", c_name="scaleOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("offset", "scale", c_name="offsetOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("antiquant_scale", "scale", c_name="antiquantScaleOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("antiquant_offset", "scale", c_name="antiquantOffsetOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("per_token_scale", "scale", c_name="perTokenScaleOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("group_list", "group_list", c_name="groupListOptional", optional=True, undefined_means_null=True),
                _in("activation_input", c_name="activationInputOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("activation_quant_scale", "scale", c_name="activationQuantScaleOptional", optional=True, is_list=True, undefined_means_null=False),
                _in("activation_quant_offset", "scale", c_name="activationQuantOffsetOptional", optional=True, is_list=True, undefined_means_null=False),
            ),
            outputs=(
                _out("out", is_list=True),
                _out("activation_feature_out", c_name="activationFeatureOutOptional", optional=True, is_list=True, undefined_means_null=False),
                _out("dyn_quant_scale_out", "scale", c_name="dynQuantScaleOutOptional", optional=True, is_list=True, undefined_means_null=False),
            ),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("split_item", required=True),
                _attr("group_type"),
                _attr("group_list_type", required=True),
                _attr("act_type"),
                _attr("epilogue_activation", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnGroupedMatmulSwigluQuant",
            family="grouped_moe",
            ecosystem="cann_aclnn",
            inputs=(
                _in("x", is_list=True),
                _in("weight", "weight", is_list=True),
                _in("weight_scale", "scale", c_name="weightScale", is_list=True),
                _in("x_scale", "scale", c_name="xScale"),
                _in("group_list", "group_list", c_name="groupList"),
            ),
            outputs=(_out("out"), _out("out_scale", "scale", c_name="outScale")),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("group_list_type", required=True),
                _attr("epilogue_activation", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnGroupedMatmulSwigluQuantV2",
            family="grouped_moe",
            ecosystem="cann_aclnn",
            aliases=("aclnnGroupedMatmulSwigluQuantWeightNzV2",),
            inputs=(
                _in("x"),
                _in("weight", "weight"),
                _in("group_list", "group_list", optional=True),
                _in("scale", "scale", optional=True),
            ),
            outputs=(_out("y"), _out("y_scale", "scale", optional=True)),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("group_list_type", required=True),
                _attr("epilogue_activation", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MoeInitRoutingV2",
            family="moe_routing",
            ecosystem="cann_aclnn",
            aliases=("npu_moe_init_routing_v2", "aclnnMoeInitRoutingV2"),
            inputs=(_in("x"), _in("expert_idx", "index", c_name="expertIdx")),
            outputs=(
                _out("expanded_x_out", c_name="expandedXOut"),
                _out("expanded_row_idx_out", "index", c_name="expandedRowIdxOut"),
                _out("expert_tokens_count_or_cumsum_out", "workspace", c_name="expertTokensCountOrCumsumOutOptional", optional=True),
                _out("expert_tokens_before_capacity_out", c_name="expertTokensBeforeCapacityOutOptional", optional=True),
            ),
            attrs=(
                _attr("tokens"),
                _attr("hidden_dim"),
                _attr("num_experts"),
                _attr("top_k"),
                _attr("active_num"),
                _attr("expert_num"),
                _attr("drop_pad_mode"),
                _attr("expert_tokens_count_or_cumsum_flag"),
                _attr("expert_tokens_before_capacity_flag", "bool"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MoeFinalizeRoutingV2",
            family="moe_routing",
            ecosystem="cann_aclnn",
            aliases=("aclnnMoeFinalizeRoutingV2",),
            inputs=(
                _in("expanded_x", c_name="expandedX"),
                _in("expanded_row_idx", "index", c_name="expandedRowIdx"),
                _in("x1", c_name="x1Optional", optional=True),
                _in("x2", c_name="x2Optional", optional=True),
                _in("bias", c_name="biasOptional", optional=True),
                _in("scales", "scale", c_name="scalesOptional", optional=True),
                _in("expert_idx", "index", c_name="expertIdxOptional", optional=True),
            ),
            outputs=(_out("out"),),
            attrs=(_attr("tokens"), _attr("hidden_dim"), _attr("top_k"), _attr("drop_pad_mode")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMoeGatingTopK",
            family="moe_routing",
            ecosystem="cann_aclnn",
            inputs=(_in("x"), _in("bias", optional=True)),
            outputs=(_out("y"), _out("expert_idx", "index"), _out("row_idx", "index", optional=True)),
            attrs=(_attr("tokens"), _attr("num_experts"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMoeGatingTopKSoftmaxV2",
            family="moe_routing",
            ecosystem="cann_aclnn",
            inputs=(_in("x"), _in("finished", optional=True)),
            outputs=(_out("y"), _out("expert_idx", "index"), _out("out")),
            attrs=(_attr("tokens"), _attr("num_experts"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMoeTokenPermute",
            family="moe_routing",
            ecosystem="cann_aclnn",
            inputs=(_in("tokens"), _in("indices", "index")),
            outputs=(_out("permuted_tokens"), _out("sorted_indices", "index")),
            attrs=(_attr("tokens"), _attr("hidden_dim"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMoeTokenUnpermute",
            family="moe_routing",
            ecosystem="cann_aclnn",
            inputs=(_in("permuted_tokens"), _in("sorted_indices", "index"), _in("probs", "scale", optional=True)),
            outputs=(_out("unpermuted_tokens"),),
            attrs=(_attr("tokens"), _attr("hidden_dim"), _attr("top_k")),
        ),
    )


def _cann_aclnn_attention_and_mla_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="aclnnFusedInferAttentionScoreV2",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FusedInferAttentionScoreV2", "FusedInferAttentionScore", "aclnnFusedInferAttentionScore"),
            inputs=(
                _in("query"),
                _in("key", is_list=True),
                _in("value", is_list=True),
                _in("pse_shift", c_name="pseShiftOptional", optional=True),
                _in("atten_mask", c_name="attenMaskOptional", optional=True),
                _in("deq_scale1", "scale", c_name="deqScale1Optional", optional=True),
                _in("quant_scale1", "scale", c_name="quantScale1Optional", optional=True),
                _in("deq_scale2", "scale", c_name="deqScale2Optional", optional=True),
                _in("quant_scale2", "scale", c_name="quantScale2Optional", optional=True),
                _in("quant_offset2", "scale", c_name="quantOffset2Optional", optional=True),
                _in("antiquant_scale", "scale", c_name="antiquantScaleOptional", optional=True),
                _in("antiquant_offset", "scale", c_name="antiquantOffsetOptional", optional=True),
                _in("block_table", "block_table", c_name="blockTableOptional", optional=True),
                _in("query_padding_size", c_name="queryPaddingSizeOptional", optional=True),
                _in("kv_padding_size", c_name="kvPaddingSizeOptional", optional=True),
                _in("key_antiquant_scale", "scale", c_name="keyAntiquantScaleOptional", optional=True),
                _in("key_antiquant_offset", "scale", c_name="keyAntiquantOffsetOptional", optional=True),
                _in("value_antiquant_scale", "scale", c_name="valueAntiquantScaleOptional", optional=True),
                _in("value_antiquant_offset", "scale", c_name="valueAntiquantOffsetOptional", optional=True),
                _in("key_shared_prefix", c_name="keySharedPrefixOptional", optional=True),
                _in("value_shared_prefix", c_name="valueSharedPrefixOptional", optional=True),
            ),
            outputs=(
                _out("attention_out", c_name="attentionOut"),
                _out("softmax_lse", "workspace", c_name="softmaxLse", optional=True),
            ),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("tokens"),
                _attr("batch_size"),
                _attr("num_heads", required=True),
                _attr("num_kv_heads"),
                _attr("head_dim", required=True),
                _attr("block_size"),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
                _attr("inner_precise"),
                _attr("softmax_lse_flag", "bool"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFusedInferAttentionScoreV3",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FusedInferAttentionScoreV3", "aclnnFusedInferAttentionScoreV4", "FusedInferAttentionScoreV4"),
            inputs=(
                _in("query"),
                _in("key", is_list=True),
                _in("value", is_list=True),
                _in("pse_shift", c_name="pseShiftOptional", optional=True),
                _in("atten_mask", c_name="attenMaskOptional", optional=True),
                _in("deq_scale1", "scale", c_name="deqScale1Optional", optional=True),
                _in("quant_scale1", "scale", c_name="quantScale1Optional", optional=True),
                _in("deq_scale2", "scale", c_name="deqScale2Optional", optional=True),
                _in("quant_scale2", "scale", c_name="quantScale2Optional", optional=True),
                _in("quant_offset2", "scale", c_name="quantOffset2Optional", optional=True),
                _in("antiquant_scale", "scale", c_name="antiquantScaleOptional", optional=True),
                _in("antiquant_offset", "scale", c_name="antiquantOffsetOptional", optional=True),
                _in("block_table", "block_table", c_name="blockTableOptional", optional=True),
                _in("query_padding_size", c_name="queryPaddingSizeOptional", optional=True),
                _in("kv_padding_size", c_name="kvPaddingSizeOptional", optional=True),
                _in("key_antiquant_scale", "scale", c_name="keyAntiquantScaleOptional", optional=True),
                _in("key_antiquant_offset", "scale", c_name="keyAntiquantOffsetOptional", optional=True),
                _in("value_antiquant_scale", "scale", c_name="valueAntiquantScaleOptional", optional=True),
                _in("value_antiquant_offset", "scale", c_name="valueAntiquantOffsetOptional", optional=True),
                _in("key_shared_prefix", c_name="keySharedPrefixOptional", optional=True),
                _in("value_shared_prefix", c_name="valueSharedPrefixOptional", optional=True),
                _in("query_rope", c_name="queryRopeOptional", optional=True),
                _in("key_rope", c_name="keyRopeOptional", optional=True),
                _in("key_rope_antiquant_scale", "scale", c_name="keyRopeAntiquantScaleOptional", optional=True),
            ),
            outputs=(
                _out("attention_out", c_name="attentionOut"),
                _out("softmax_lse", "workspace", c_name="softmaxLse"),
            ),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("tokens"),
                _attr("batch_size"),
                _attr("num_heads", required=True),
                _attr("num_kv_heads"),
                _attr("head_dim", required=True),
                _attr("block_size"),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
                _attr("inner_precise"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFlashAttentionScore",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FlashAttentionScore",),
            inputs=(
                _in("query"),
                _in("key", "kv_cache", optional=True),
                _in("value", "kv_cache", optional=True),
                _in("mask", "index", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("block_table", "block_table", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("num_heads", required=True),
                _attr("num_kv_heads"),
                _attr("head_dim", required=True),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFlashAttentionVarLenScore",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FlashAttentionVarLenScore",),
            inputs=(
                _in("query"),
                _in("key"),
                _in("value"),
                _in("real_shift", c_name="realShiftOptional", optional=True),
                _in("drop_mask", c_name="dropMaskOptional", optional=True),
                _in("padding_mask", c_name="paddingMaskOptional", optional=True),
                _in("atten_mask", c_name="attenMaskOptional", optional=True),
            ),
            outputs=(
                _out("softmax_max_out", "workspace", c_name="softmaxMaxOut"),
                _out("softmax_sum_out", "workspace", c_name="softmaxSumOut"),
                _out("softmax_out_out", "workspace", c_name="softmaxOutOut"),
                _out("attention_out_out", c_name="attentionOutOut"),
            ),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("head_num", required=True),
                _attr("head_dim", required=True),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
                _attr("inner_precise"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFlashAttentionVarLenScoreV2",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FlashAttentionVarLenScoreV2",),
            inputs=(
                _in("query"),
                _in("key"),
                _in("value"),
                _in("real_shift", c_name="realShiftOptional", optional=True),
                _in("drop_mask", c_name="dropMaskOptional", optional=True),
                _in("padding_mask", c_name="paddingMaskOptional", optional=True),
                _in("atten_mask", c_name="attenMaskOptional", optional=True),
            ),
            outputs=(
                _out("softmax_max_out", "workspace", c_name="softmaxMaxOut"),
                _out("softmax_sum_out", "workspace", c_name="softmaxSumOut"),
                _out("softmax_out_out", "workspace", c_name="softmaxOutOut"),
                _out("attention_out_out", c_name="attentionOutOut"),
            ),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("head_num", required=True),
                _attr("head_dim", required=True),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFlashAttentionVarLenScoreV4",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("FlashAttentionVarLenScoreV4",),
            inputs=(
                _in("query"),
                _in("key"),
                _in("value"),
                _in("real_shift", c_name="realShiftOptional", optional=True),
                _in("drop_mask", c_name="dropMaskOptional", optional=True),
                _in("padding_mask", c_name="paddingMaskOptional", optional=True),
                _in("atten_mask", c_name="attenMaskOptional", optional=True),
            ),
            outputs=(
                _out("softmax_max_out", "workspace", c_name="softmaxMaxOut"),
                _out("softmax_sum_out", "workspace", c_name="softmaxSumOut"),
                _out("softmax_out_out", "workspace", c_name="softmaxOutOut"),
                _out("attention_out_out", c_name="attentionOutOut"),
            ),
            attrs=(
                _attr("input_layout", "str", required=True),
                _attr("head_num", required=True),
                _attr("head_dim", required=True),
                _attr("scale_value", "float", required=True),
                _attr("sparse_mode", required=True),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MlaPrologV2",
            family="mla_prolog",
            ecosystem="cann_aclnn",
            aliases=("npu_mla_prolog_v2", "MLAPO", "aclnnMlaPrologV2"),
            inputs=(
                _in("token_x", c_name="tokenX"),
                _in("weight_dq", "weight", c_name="weightDq"),
                _in("weight_uq_qr", "weight", c_name="weightUqQr"),
                _in("weight_uk", "weight", c_name="weightUk"),
                _in("weight_dkv_kr", "weight", c_name="weightDkvKr"),
                _in("rmsnorm_gamma_cq", c_name="rmsnormGammaCq"),
                _in("rmsnorm_gamma_ckv", c_name="rmsnormGammaCkv"),
                _in("rope_sin", c_name="ropeSin"),
                _in("rope_cos", c_name="ropeCos"),
                _in("cache_index", "kv_cache", c_name="cacheIndex"),
                _in("kv_cache_ref", "kv_cache", c_name="kvCacheRef"),
                _in("kr_cache_ref", "kv_cache", c_name="krCacheRef"),
                _in("dequant_scale_x", "scale", c_name="dequantScaleXOptional", optional=True),
                _in("dequant_scale_w_dq", "scale", c_name="dequantScaleWDqOptional", optional=True),
                _in("dequant_scale_w_uq_qr", "scale", c_name="dequantScaleWUqQrOptional", optional=True),
                _in("dequant_scale_w_dkv_kr", "scale", c_name="dequantScaleWDkvKrOptional", optional=True),
                _in("quant_scale_ckv", "scale", c_name="quantScaleCkvOptional", optional=True),
                _in("quant_scale_ckr", "scale", c_name="quantScaleCkrOptional", optional=True),
                _in("smooth_scales_cq", "scale", c_name="smoothScalesCqOptional", optional=True),
            ),
            outputs=(
                _out("query_out", c_name="queryOut"),
                _out("query_rope_out", c_name="queryRopeOut"),
                _out("dequant_scale_q_nope_out", "scale", c_name="dequantScaleQNopeOutOptional", optional=True),
            ),
            attrs=(
                _attr("tokens"),
                _attr("hidden_dim"),
                _attr("q_lora_rank"),
                _attr("kv_lora_rank"),
                _attr("qk_rope_head_dim"),
                _attr("rmsnorm_epsilon_cq", "float"),
                _attr("rmsnorm_epsilon_ckv", "float"),
                _attr("cache_mode", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MlaPrologV3",
            family="mla_prolog",
            ecosystem="cann_aclnn",
            aliases=(
                "aclnnMlaPrologV3",
                "npu_mla_prolog_v3",
                "aclnnMlaPrologV3WeightNz",
                "aclnnMlaPrologV4WeightNz",
            ),
            inputs=(
                _in("query"),
                _in("query_rope", optional=True),
                _in("kv_cache", "kv_cache"),
                _in("kv_cache_rope", "kv_cache", optional=True),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("sin", "index", optional=True),
                _in("cos", "index", optional=True),
            ),
            outputs=(_out("query_out"), _out("kv_cache_out", "kv_cache", optional=True)),
            attrs=(_attr("head_num"), _attr("kv_lora_rank"), _attr("qk_rope_head_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="QuantLightningIndexer",
            family="sparse_indexer",
            ecosystem="cann_aclnn",
            aliases=(
                "npu_quant_lightning_indexer",
                "aclnnQuantLightningIndexer",
                "aclnnQuantLightningIndexerV2",
                "aclnnLightningIndexer",
                "aclnnInnerLightningIndexerV2",
                "aclnnInnerQuantLightningIndexer",
            ),
            inputs=(
                _in("query"),
                _in("key"),
                _in("weights", "weight"),
                _in("query_dequant_scale", "scale", c_name="queryDequantScale"),
                _in("key_dequant_scale", "scale", c_name="keyDequantScale"),
                _in("actual_seq_lengths_query", "seq_lens", c_name="actualSeqLengthsQueryOptional", optional=True),
                _in("actual_seq_lengths_key", "seq_lens", c_name="actualSeqLengthsKeyOptional", optional=True),
                _in("block_table", "block_table", c_name="blockTableOptional", optional=True),
            ),
            outputs=(_out("out"),),
            attrs=(
                _attr("tokens"),
                _attr("indexer_heads"),
                _attr("indexer_head_dim"),
                _attr("block_size"),
                _attr("query_quant_mode"),
                _attr("key_quant_mode"),
                _attr("layout_query", "str"),
                _attr("layout_key", "str"),
                _attr("sparse_count"),
                _attr("sparse_mode"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnApplyRotaryPosEmb",
            family="rotary",
            ecosystem="cann_aclnn",
            aliases=("npu_apply_rotary_pos_emb", "aclnnInplacePartialRotaryMul", "InplacePartialRotaryMul"),
            inputs=(
                _in("query_ref", c_name="queryRef"),
                _in("key_ref", c_name="keyRef"),
                _in("cos"),
                _in("sin"),
            ),
            outputs=(),
            attrs=(_attr("head_dim"), _attr("layout"), _attr("rotary_mode", "str")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnApplyRotaryPosEmbV2",
            family="rotary",
            ecosystem="cann_aclnn",
            aliases=("npu_apply_rotary_pos_emb_v2",),
            inputs=(
                _in("query_ref", c_name="queryRef"),
                _in("key_ref", c_name="keyRef"),
                _in("cos"),
                _in("sin"),
            ),
            outputs=(),
            attrs=(_attr("head_dim"), _attr("layout"), _attr("rotary_mode", "str", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnSparseFlashAttention",
            family="attention",
            ecosystem="cann_aclnn",
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("value", "kv_cache"),
                _in("sparse_indices", "index"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(
                _attr("tokens"),
                _attr("num_heads"),
                _attr("head_dim"),
                _attr("top_k"),
                _attr("block_size"),
                _attr("scale_value", "float"),
                _attr("sparse_mode"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnFlashMla",
            family="mla",
            ecosystem="cann_aclnn",
            aliases=("aclnnMixedQuantSparseFlashMla",),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table"),
                _in("seq_lens", "seq_lens"),
                _in("topk_indices", "index", optional=True),
            ),
            outputs=(_out("attention_out"), _out("softmax_lse", "workspace", optional=True)),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("kv_lora_rank"), _attr("qk_rope_head_dim"), _attr("top_k"), _attr("block_size")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnGenericBlockSparseAttention",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("aclnnBlockSparseAttention",),
            inputs=(_in("query"), _in("key", "kv_cache"), _in("value", "kv_cache"), _in("block_mask", "index", optional=True)),
            outputs=(_out("attention_out"),),
            attrs=(_attr("num_heads"), _attr("head_dim"), _attr("block_size"), _attr("scale_value", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnRingAttentionUpdateV2",
            family="attention",
            ecosystem="cann_aclnn",
            aliases=("aclnnRingAttentionUpdate",),
            inputs=(_in("prev_out"), _in("prev_lse"), _in("cur_out"), _in("cur_lse")),
            outputs=(_out("out"), _out("lse")),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnCausalConv1d",
            family="recurrent",
            ecosystem="cann_aclnn",
            inputs=(_in("x"), _in("weight", "weight"), _in("conv_state", "kv_cache"), _in("bias", optional=True)),
            outputs=(_out("out"), _out("conv_state_out", "kv_cache", optional=True)),
            attrs=(_attr("channels"), _attr("kernel_width"), _attr("has_bias", "bool")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnChunkGatedDeltaRule",
            family="linear_attention",
            ecosystem="cann_aclnn",
            aliases=("aclnnChunkGatedDeltaRuleArch22", "aclnnChunkGatedDeltaRuleArch35", "aclnnChunkGatedDeltaRuleFwd"),
            inputs=(_in("q"), _in("k"), _in("v"), _in("g"), _in("beta"), _in("initial_state", "kv_cache", optional=True)),
            outputs=(_out("out"), _out("final_state", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("chunk_size")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnRecurrentGatedDeltaRule",
            family="linear_attention",
            ecosystem="cann_aclnn",
            inputs=(_in("q"), _in("k"), _in("v"), _in("state", "kv_cache"), _in("beta", optional=True), _in("gate", optional=True)),
            outputs=(_out("out"), _out("state_out", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnScatterPaKvCache",
            family="cache_store",
            ecosystem="cann_aclnn",
            aliases=("ScatterPaKvCache",),
            inputs=(
                _in("key"),
                _in("key_cache", "kv_cache"),
                _in("slot_mapping", "index"),
                _in("value", optional=True),
                _in("value_cache", "kv_cache", optional=True),
            ),
            outputs=(_out("key_cache_out", "kv_cache"), _out("value_cache_out", "kv_cache", optional=True)),
            attrs=(_attr("tokens"), _attr("num_kv_heads"), _attr("head_dim")),
        ),
    )


def _cann_aclnn_norm_quant_and_vector_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="aclnnRmsNorm",
            family="norm",
            ecosystem="cann_aclnn",
            aliases=("npu_rms_norm", "RmsNorm"),
            inputs=(_in("x"), _in("gamma")),
            outputs=(_out("y"), _out("rstd")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnGemmaRmsNorm",
            family="norm",
            ecosystem="cann_aclnn",
            aliases=("GemmaRmsNorm",),
            inputs=(_in("x"), _in("gamma", "weight")),
            outputs=(_out("y"), _out("rstd", optional=True)),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnAddRmsNorm",
            family="norm",
            ecosystem="cann_aclnn",
            aliases=("npu_add_rms_norm", "AddRmsNorm"),
            inputs=(_in("x1"), _in("x2"), _in("gamma")),
            outputs=(_out("y"), _out("rstd"), _out("x_out", c_name="xOut")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnAddRmsNormQuant",
            family="norm",
            ecosystem="cann_aclnn",
            aliases=("AddRmsNormQuant",),
            inputs=(
                _in("x1"),
                _in("x2"),
                _in("gamma", "weight"),
                _in("scale", "scale", optional=True),
                _in("offset", "scale", optional=True),
            ),
            outputs=(_out("y"), _out("rstd", optional=True)),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnAddRmsNormDynamicQuant",
            family="norm",
            ecosystem="cann_aclnn",
            aliases=("aclnnAddRmsNormDynamicQuantV2",),
            inputs=(
                _in("x1"),
                _in("x2"),
                _in("gamma"),
                _in("smooth_scale1", "scale", c_name="smoothScale1", optional=True),
                _in("smooth_scale2", "scale", c_name="smoothScale2", optional=True),
            ),
            outputs=(
                _out("y"),
                _out("x_out", c_name="xOut"),
                _out("scale1", "scale"),
                _out("scale2", "scale"),
            ),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnDynamicQuant",
            family="quant",
            ecosystem="cann_aclnn",
            aliases=("aclnnDynamicQuantV2", "DynamicQuantV2"),
            inputs=(_in("x"), _in("smooth_scales", "scale", c_name="smoothScales", optional=True)),
            outputs=(_out("y"), _out("scale", "scale")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("dst_type")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnDynamicBlockQuantV2",
            family="quant",
            ecosystem="cann_aclnn",
            inputs=(_in("x"), _in("smooth_scales", "scale", optional=True)),
            outputs=(_out("y"), _out("scale", "scale")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("scale_group_size")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnSwiGlu",
            family="vector",
            ecosystem="cann_aclnn",
            aliases=("SwiGlu",),
            inputs=(_in("x"),),
            outputs=(_out("y"),),
            attrs=(_attr("rows"), _attr("intermediate_dim"), _attr("dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnSwiGluQuant",
            family="vector",
            ecosystem="cann_aclnn",
            aliases=("aclnnDequantSwigluQuant", "aclnnDequantSituQuant", "aclnnClippedSwiglu"),
            inputs=(_in("x"), _in("smooth_scale", "scale", optional=True)),
            outputs=(_out("y"), _out("scale", "scale", optional=True)),
            attrs=(_attr("rows"), _attr("intermediate_dim"), _attr("dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnClamp",
            family="vector",
            ecosystem="cann_aclnn",
            inputs=(_in("x"),),
            outputs=(_out("out"),),
            attrs=(_attr("rows"), _attr("hidden_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnCat",
            family="vector",
            ecosystem="cann_aclnn",
            aliases=("aclnnConstantPadNd", "aclnnInplaceZero", "aclnnIndex"),
            inputs=(_in("x"),),
            outputs=(_out("out"),),
            attrs=(),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnTextGatedResidual",
            family="hyper_connections",
            ecosystem="cann_aclnn",
            inputs=(_in("x"), _in("residual"), _in("gate")),
            outputs=(_out("out"),),
            attrs=(_attr("rows"), _attr("hidden_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnKvCompressEpilog",
            family="cache_store",
            ecosystem="cann_aclnn",
            aliases=("aclnnIndexerQuantCache", "aclnnKvRmsNormRopeCacheV2"),
            inputs=(_in("x"), _in("kv_cache", "kv_cache", optional=True)),
            outputs=(_out("out"), _out("kv_cache_out", "kv_cache", optional=True)),
            attrs=(_attr("tokens"), _attr("hidden_dim")),
        ),
    )


def _torch_npu_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="QuantBatchMatmulV3",
            family="matrix",
            ecosystem="torch_npu",
            aliases=("quantbatchmatmulv3",),
            inputs=(
                _in("x1"),
                _in("x2"),
                _in("scale", "scale"),
                _in("offset", "scale", optional=True),
                _in("pertoken_scale", "scale", c_name="pertokenScale", optional=True),
                _in("bias", optional=True),
            ),
            outputs=(_out("out"),),
            attrs=(
                _attr("m"),
                _attr("n"),
                _attr("k"),
                _attr("transpose_a", "bool"),
                _attr("transpose_b", "bool", required=True),
                _attr("quant_mode", "str", required=True),
                _attr("group_size"),
                _attr("has_bias", "bool"),
                _attr("has_offset", "bool"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="QuantGroupMatmul",
            family="grouped_moe",
            ecosystem="torch_npu",
            inputs=(
                _in("x"),
                _in("weight", "weight"),
                _in("group_list", "group_list", optional=True),
                _in("scale", "scale", optional=True),
                _in("bias", "weight", optional=True),
            ),
            outputs=(_out("y"),),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("group_list_type", required=True),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="GroupedMatmulSwigluQuantV2",
            family="grouped_moe",
            ecosystem="torch_npu",
            aliases=("groupedmatmulswigluquantv2",),
            inputs=(
                _in("x"),
                _in("weight", "weight"),
                _in("group_list", "group_list", optional=True),
                _in("scale", "scale", optional=True),
            ),
            outputs=(_out("y"), _out("y_scale", "scale", optional=True)),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("group_list_type", required=True),
                _attr("epilogue_activation", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MoeInitRoutingV3",
            family="moe_routing",
            ecosystem="torch_npu",
            aliases=("aclnnMoeInitRoutingV3", "moeinitroutingv3"),
            inputs=(
                _in("x"),
                _in("expert_idx", "index"),
                _in("scale", "scale", optional=True),
                _in("offset", "index", optional=True),
            ),
            outputs=(
                _out("expanded_x"),
                _out("expanded_row_idx", "index"),
                _out("expert_tokens_count_or_cumsum", "index"),
            ),
            attrs=(
                _attr("tokens"),
                _attr("hidden_dim"),
                _attr("num_experts"),
                _attr("top_k"),
                _attr("scale_group_size"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MoeGatingTopKSoftmax",
            family="moe_routing",
            ecosystem="torch_npu",
            aliases=("torch_npu.npu_moe_gating_top_k",),
            inputs=(_in("x"), _in("finished", optional=True)),
            outputs=(_out("y"), _out("expert_idx", c_name="expertIdx", role="index"), _out("out")),
            attrs=(_attr("tokens"), _attr("num_experts"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="AddRmsNormDynamicMxQuant",
            family="norm",
            ecosystem="torch_npu",
            aliases=("addrmsnormdynamicmxquant", "aclnnAddRmsNormDynamicMxQuant"),
            inputs=(_in("x1"), _in("x2"), _in("gamma", "weight")),
            outputs=(_out("y"), _out("rstd"), _out("scale", "scale", optional=True)),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("scale_group_size"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="AttnResFwd",
            family="hyper_connections",
            ecosystem="torch_npu",
            aliases=("attnres", "attnresfwd", "aclnnAttnResFwd", "attn_res_fwd", "_C_ascend.attn_res_fwd"),
            inputs=(
                _in("prefix_sum"),
                _in("addend", optional=True),
                _in("block_residual"),
                _in("proj_weight", "weight"),
                _in("norm_weight", "weight"),
                _in("output_norm_weight", "weight", optional=True),
            ),
            outputs=(_out("hidden_states"), _out("prefix_out"), _out("materialized")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("num_valid_blocks")),
        ),
        AbiSignatureTemplate(
            abi_id="HcPost",
            family="hyper_connections",
            ecosystem="torch_npu",
            aliases=("aclnnHcPost", "hcpost", "_C_ascend.hc_post"),
            inputs=(_in("x"), _in("residual"), _in("post"), _in("comb")),
            outputs=(_out("y"),),
            attrs=(_attr("rows"), _attr("hidden_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="HcPre",
            family="hyper_connections",
            ecosystem="torch_npu",
            aliases=("aclnnHcPre", "hcpre", "hc_pre_sinkhorn", "_C_ascend.hc_pre"),
            inputs=(
                _in("x"),
                _in("hc_fn", "weight"),
                _in("hc_scale", "scale"),
                _in("hc_base", "weight"),
                _in("pre_mix", optional=True),
            ),
            outputs=(_out("y"), _out("post"), _out("comb_frag"), _out("pre", optional=True)),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("hc_mult")),
        ),
        AbiSignatureTemplate(
            abi_id="ChunkGatedDeltaRule",
            family="linear_attention",
            ecosystem="torch_npu",
            aliases=("chunkgateddeltarulefwd",),
            inputs=(
                _in("q"),
                _in("k"),
                _in("v"),
                _in("beta"),
                _in("g"),
                _in("initial_state", c_name="initialState"),
                _in("actual_seq_lengths", "seq_lens", c_name="actualSeqLengths"),
            ),
            outputs=(_out("o"), _out("final_state", c_name="finalState")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("chunk_size"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="RecurrentGatedDeltaRule",
            family="linear_attention",
            ecosystem="torch_npu",
            aliases=("recurrentgateddeltarule",),
            inputs=(
                _in("query"),
                _in("key"),
                _in("value"),
                _in("state", "kv_cache"),
                _in("beta", optional=True),
                _in("gate", optional=True),
            ),
            outputs=(_out("out"), _out("state_out", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_add_rms_norm",
            family="norm",
            ecosystem="torch_npu",
            inputs=(_in("x1"), _in("x2"), _in("gamma")),
            outputs=(_out("y"), _out("rstd"), _out("x_out")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_rms_norm",
            family="norm",
            ecosystem="torch_npu",
            inputs=(_in("x"), _in("gamma")),
            outputs=(_out("y"), _out("rstd")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_dynamic_quant",
            family="quant",
            ecosystem="torch_npu",
            inputs=(_in("x"), _in("smooth_scales", "scale", optional=True)),
            outputs=(_out("y"), _out("scale", "scale")),
            attrs=(_attr("rows"), _attr("hidden_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_grouped_matmul",
            family="grouped_moe",
            ecosystem="torch_npu",
            inputs=(_in("x", is_list=True), _in("weight", "weight", is_list=True), _in("group_list", "group_list", optional=True)),
            outputs=(_out("out", is_list=True),),
            attrs=(_attr("tokens"), _attr("num_experts"), _attr("k"), _attr("n"), _attr("transpose_b", "bool", required=True), _attr("group_list_type", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_moe_finalize_routing",
            family="moe_routing",
            ecosystem="torch_npu",
            inputs=(_in("expanded_x"), _in("expanded_row_idx", "index")),
            outputs=(_out("out"),),
            attrs=(_attr("tokens"), _attr("hidden_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_moe_init_routing_v2",
            family="moe_routing",
            ecosystem="torch_npu",
            inputs=(_in("x"), _in("expert_idx", "index")),
            outputs=(_out("expanded_x"), _out("expanded_row_idx", "index")),
            attrs=(_attr("tokens"), _attr("hidden_dim"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_rotary_mul",
            family="rotary",
            ecosystem="torch_npu",
            inputs=(_in("x"), _in("r1"), _in("r2")),
            outputs=(_out("out"),),
            attrs=(_attr("head_dim"), _attr("rotary_mode", "str")),
        ),
        AbiSignatureTemplate(
            abi_id="torch_npu.npu_transpose_batchmatmul",
            family="matrix",
            ecosystem="torch_npu",
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True)),
        ),
    )


def _vllm_ascend_csrc_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="CausalConv1d",
            family="recurrent",
            ecosystem="vllm_ascend_csrc",
            aliases=("causal_conv1d_fn",),
            inputs=(
                _in("x"),
                _in("weight", "weight"),
                _in("bias", optional=True),
                _in("conv_states", c_name="convStates"),
                _in("has_initial_state", c_name="hasInitialState"),
                _in("cache_indices", "kv_cache", c_name="cacheIndices"),
                _in("query_start_loc", "seq_lens", c_name="queryStartLoc"),
            ),
            outputs=(_out("out"),),
            attrs=(_attr("channels"), _attr("kernel_width"), _attr("has_bias", "bool"), _attr("is_varlen", "bool"), _attr("batch_size")),
        ),
        AbiSignatureTemplate(
            abi_id="FusedRecurrentGatedDeltaRule",
            family="linear_attention",
            ecosystem="vllm_ascend_csrc",
            inputs=(
                _in("q"),
                _in("k"),
                _in("v"),
                _in("g"),
                _in("beta"),
                _in("initial_state", c_name="initialState"),
                _in("cu_seqlens", "seq_lens", c_name="cuSeqlens", optional=True),
                _in("ssm_state_indices", c_name="ssmStateIndices", optional=True),
                _in("num_accepted_tokens", c_name="numAcceptedTokens", optional=True),
            ),
            outputs=(_out("o"),),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="GroupedMatmulSwigluQuant",
            family="grouped_moe",
            ecosystem="vllm_ascend_csrc",
            inputs=(
                _in("x"),
                _in("weight", "weight"),
                _in("bias"),
                _in("offset", "scale"),
                _in("weight_scale", "scale", c_name="weightScale"),
                _in("x_scale", "scale", c_name="xScale"),
                _in("group_list", "group_list", c_name="groupList"),
            ),
            outputs=(
                _out("output"),
                _out("output_scale", "scale", c_name="outputScale"),
                _out("output_offset", "scale", c_name="outputOffset"),
            ),
            attrs=(
                _attr("tokens"),
                _attr("num_experts"),
                _attr("k"),
                _attr("n"),
                _attr("transpose_b", "bool", required=True),
                _attr("group_list_type", required=True),
                _attr("epilogue_activation", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="KvQuantSparseFlashAttention",
            family="attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("kvquantsparseflashattention", "aclnnKvQuantSparseFlashAttention", "aclnnKvQuantSparseFlashAttentionVllm"),
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("value", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("dequant_scale", "scale", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim"), _attr("block_size"), _attr("quant_mode"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="LightningIndexer",
            family="sparse_indexer",
            ecosystem="vllm_ascend_csrc",
            aliases=("lightningindexer",),
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
            ),
            outputs=(_out("indexer_out"),),
            attrs=(_attr("tokens"), _attr("indexer_heads"), _attr("indexer_head_dim"), _attr("block_size"), _attr("top_k"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="VllmAscendQuantLightningIndexerV2",
            family="sparse_indexer",
            ecosystem="vllm_ascend_csrc",
            aliases=("vllmascendquantlightningindexerv2", "aclnnVllmAscendQuantLightningIndexerV2"),
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("query_scale", "scale", optional=True),
                _in("key_scale", "scale", optional=True),
            ),
            outputs=(_out("indexer_out"),),
            attrs=(_attr("tokens"), _attr("indexer_heads"), _attr("indexer_head_dim"), _attr("block_size"), _attr("top_k"), _attr("quant_mode")),
        ),
        AbiSignatureTemplate(
            abi_id="MegaGdnDecode",
            family="linear_attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("megagdndecode",),
            inputs=(
                _in("query"),
                _in("key"),
                _in("value"),
                _in("state", "kv_cache"),
                _in("gate", optional=True),
            ),
            outputs=(_out("out"), _out("state_out", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="MqsmlaKernel",
            family="mla",
            ecosystem="vllm_ascend_csrc",
            aliases=("mqsmlakernel___call__", "mqsmlakernelcall"),
            inputs=(
                _in("query"),
                _in("key", "kv_cache", optional=True),
                _in("value", "kv_cache", optional=True),
                _in("original_kv_cache", "kv_cache"),
                _in("seq_lens", "seq_lens", optional=True),
                _in("compressed_kv_cache", "kv_cache", optional=True),
                _in("compressed_seq_lens", "seq_lens", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("sparse_block_size"), _attr("softmax_scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="PaMlaAttention",
            family="mla",
            ecosystem="vllm_ascend_csrc",
            aliases=("pamla", "pamlaattention"),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("rope_cache", "kv_cache", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("num_kv_heads"), _attr("kv_lora_rank"), _attr("block_size"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="SmlaVa",
            family="mla",
            ecosystem="vllm_ascend_csrc",
            aliases=("smlava",),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("kv_lora_rank"), _attr("block_size"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="SparseFlashAttention",
            family="attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("sparseflashattention",),
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("value", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("sparse_indices", "index", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim"), _attr("top_k"), _attr("block_size"), _attr("sparse_mode"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="SparseFlashAttentionLse",
            family="attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("sparseflashattentionlse",),
            inputs=(
                _in("query"),
                _in("key", "kv_cache"),
                _in("value", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
            ),
            outputs=(_out("attention_out"), _out("lse", optional=True)),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim"), _attr("block_size"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="SparseFlashMla",
            family="mla",
            ecosystem="vllm_ascend_csrc",
            aliases=("sparseflashmla", "aclnnSparseFlashMla"),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table", optional=True),
                _in("seq_lens", "seq_lens", optional=True),
                _in("sparse_indices", "index", optional=True),
                _in("rope_cache", "kv_cache", optional=True),
            ),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("kv_lora_rank"), _attr("top_k"), _attr("block_size"), _attr("sparse_mode"), _attr("scale", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnPagedAttention",
            family="attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("PagedAttention",),
            inputs=(
                _in("query"),
                _in("key_cache", "kv_cache", c_name="keyCache"),
                _in("value_cache", "kv_cache", c_name="valueCache"),
                _in("block_table", "block_table", c_name="blockTable"),
                _in("context_lens", "seq_lens", c_name="contextLens"),
            ),
            outputs=(_out("out"),),
            attrs=(
                _attr("tokens"),
                _attr("num_heads", required=True),
                _attr("num_kv_heads", required=True),
                _attr("head_dim", required=True),
                _attr("block_size"),
                _attr("scale_value", "float", required=True),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="AddRmsNormBias",
            family="norm",
            ecosystem="vllm_ascend_csrc",
            aliases=("_C_ascend.add_rms_norm_bias",),
            inputs=(_in("x"), _in("residual"), _in("gamma", "weight"), _in("bias", "weight", optional=True)),
            outputs=(_out("y"), _out("residual_out")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="ChunkKdaFwd",
            family="linear_attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("aclnnChunkKdaFwdV2",),
            inputs=(_in("q"), _in("k"), _in("v"), _in("g"), _in("beta"), _in("initial_state", "kv_cache", optional=True)),
            outputs=(_out("out"), _out("final_state", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("chunk_size")),
        ),
        AbiSignatureTemplate(
            abi_id="RecurrentKda",
            family="linear_attention",
            ecosystem="vllm_ascend_csrc",
            aliases=("aclnnRecurrentKda",),
            inputs=(_in("q"), _in("k"), _in("v"), _in("g"), _in("beta"), _in("state", "kv_cache")),
            outputs=(_out("out"), _out("state_out", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="IndexerRegionScore",
            family="sparse_indexer",
            ecosystem="vllm_ascend_csrc",
            aliases=("aclnnIndexerRegionScore", "KeyPool", "aclnnKeyPool", "MsaIndexScore", "aclnnMsaIndexScore"),
            inputs=(_in("query"), _in("key", "kv_cache"), _in("block_table", "block_table", optional=True)),
            outputs=(_out("scores"),),
            attrs=(_attr("tokens"), _attr("indexer_heads"), _attr("indexer_head_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="SparseAttnSharedkv",
            family="sharedkv",
            ecosystem="vllm_ascend_csrc",
            inputs=(_in("query"), _in("key_cache", "kv_cache")),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim"), _attr("block_size")),
        ),
        AbiSignatureTemplate(
            abi_id="dispatch_ffn_combine",
            family="moe_transport",
            ecosystem="vllm_ascend_csrc",
            aliases=("_C_ascend.dispatch_ffn_combine",),
            inputs=(_in("x"), _in("expert_ids", "index"), _in("w1", "weight"), _in("w2", "weight")),
            outputs=(_out("out"),),
            attrs=(_attr("tokens"), _attr("hidden_dim"), _attr("world_size"), _attr("top_k")),
        ),
        AbiSignatureTemplate(
            abi_id="GenericBlockSparseAttentionMetadata",
            family="metadata",
            ecosystem="vllm_ascend_csrc",
            aliases=(
                "aclnnGenericBlockSparseAttentionMetadata",
                "LightningIndexerV2Metadata",
                "aclnnLightningIndexerV2Metadata",
                "SparseFlashMlaMetadata",
                "aclnnSparseFlashMlaMetadata",
                "VllmAscendQuantLightningIndexerV2Metadata",
                "aclnnVllmAscendQuantLightningIndexerV2Metadata",
            ),
            inputs=(_in("seq_lens", "seq_lens"), _in("block_table", "block_table", optional=True)),
            outputs=(_out("metadata", "workspace"),),
            attrs=(),
        ),
    )


def _hccl_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        AbiSignatureTemplate(
            abi_id="HcclAllGather",
            family="collectives",
            ecosystem="hccl",
            aliases=("hcom_allGather", "hcom_allgather"),
            inputs=(_in("input"),),
            outputs=(_out("output"),),
            attrs=(
                _attr("comm_op", "str"),
                _attr("world_size", required=True),
                _attr("dtype", "str"),
                _attr("payload_bytes"),
                _attr("group", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="HcclAllReduce",
            family="collectives",
            ecosystem="hccl",
            aliases=("hcom_allReduce", "hcom_allreduce", "HcclAllreduce"),
            inputs=(_in("tensor"),),
            outputs=(),
            attrs=(
                _attr("comm_op", "str"),
                _attr("world_size", required=True),
                _attr("dtype", "str"),
                _attr("payload_bytes"),
                _attr("group", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="HcclAlltoAll",
            family="collectives",
            ecosystem="hccl",
            aliases=("hcom_alltoall",),
            inputs=(_in("input"),),
            outputs=(_out("output"),),
            attrs=(
                _attr("comm_op", "str"),
                _attr("world_size", required=True),
                _attr("dtype", "str"),
                _attr("payload_bytes"),
                _attr("group", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="HcclAlltoAllV",
            family="collectives",
            ecosystem="hccl",
            aliases=("hcom_alltoallv",),
            inputs=(_in("input"),),
            outputs=(_out("output"),),
            attrs=(
                _attr("comm_op", "str"),
                _attr("world_size", required=True),
                _attr("dtype", "str"),
                _attr("payload_bytes"),
                _attr("output_split_sizes", "int_array"),
                _attr("input_split_sizes", "int_array"),
                _attr("group", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="HcclReduceScatter",
            family="collectives",
            ecosystem="hccl",
            aliases=("hcom_reduceScatter", "hcom_reducescatter"),
            inputs=(_in("input"),),
            outputs=(_out("output"),),
            attrs=(
                _attr("comm_op", "str"),
                _attr("world_size", required=True),
                _attr("dtype", "str"),
                _attr("payload_bytes"),
                _attr("group", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnAllGatherMatmulV2",
            family="collectives",
            ecosystem="hccl",
            inputs=(_in("input"), _in("weight", "weight"), _in("bias", optional=True)),
            outputs=(_out("output"),),
            attrs=(_attr("comm_op", "str"), _attr("world_size", required=True), _attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool")),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMatmulReduceScatterV2",
            family="collectives",
            ecosystem="hccl",
            inputs=(_in("input"), _in("weight", "weight"), _in("bias", optional=True)),
            outputs=(_out("output"),),
            attrs=(_attr("comm_op", "str"), _attr("world_size", required=True), _attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool")),
        ),
        AbiSignatureTemplate(
            abi_id="MoeDistributeDispatchV3",
            family="moe_transport",
            ecosystem="hccl",
            aliases=("npu_moe_distribute_dispatch_v3", "aclnnMoeDistributeDispatchV2", "aclnnMoeDistributeDispatchV3"),
            inputs=(
                _in("x"),
                _in("expert_ids", c_name="expertIds"),
                _in("scales", "scale", c_name="scalesOptional", optional=True),
                _in("x_active_mask", c_name="xActiveMaskOptional", optional=True),
                _in("expert_scales", "scale", c_name="expertScalesOptional", optional=True),
                _in("elastic_info", c_name="elasticInfoOptional", optional=True),
            ),
            outputs=(
                _out("expand_x_out", c_name="expandXOut"),
                _out("dynamic_scales_out", "scale", c_name="dynamicScalesOut"),
                _out("assist_info_for_combine_out", "workspace", c_name="assistInfoForCombineOut"),
                _out("expert_token_nums_out", "seq_lens", c_name="expertTokenNumsOut"),
                _out("ep_recv_counts_out", "workspace", c_name="epRecvCountsOut"),
                _out("tp_recv_counts_out", "workspace", c_name="tpRecvCountsOut"),
                _out("expand_scales_out", "scale", c_name="expandScalesOut"),
            ),
            attrs=(
                _attr("comm_op", "str"),
                _attr("tokens"),
                _attr("hidden_dim"),
                _attr("world_size", required=True),
                _attr("top_k"),
                _attr("moe_expert_num"),
                _attr("comm_quant_mode", "str"),
                _attr("comm_alg", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="MoeDistributeCombineV3",
            family="moe_transport",
            ecosystem="hccl",
            aliases=("npu_moe_distribute_combine_v3", "aclnnMoeDistributeCombineV2", "aclnnMoeDistributeCombineV3"),
            inputs=(
                _in("expand_x", c_name="expandX"),
                _in("expert_ids", c_name="expertIds"),
                _in("assist_info_for_combine", c_name="assistInfoForCombine"),
                _in("ep_send_counts", c_name="epSendCounts"),
                _in("expert_scales", "scale", c_name="expertScales"),
                _in("tp_send_counts", c_name="tpSendCountsOptional", optional=True),
                _in("x_active_mask", c_name="xActiveMaskOptional", optional=True),
                _in("activation_scale", "scale", c_name="activationScaleOptional", optional=True),
                _in("weight_scale", "scale", c_name="weightScaleOptional", optional=True),
                _in("group_list", "group_list", c_name="groupListOptional", optional=True),
                _in("expand_scales", "scale", c_name="expandScalesOptional", optional=True),
                _in("shared_expert_x", c_name="sharedExpertXOptional", optional=True),
                _in("elastic_info", c_name="elasticInfoOptional", optional=True),
                _in("ori_x", c_name="oriXOptional", optional=True),
                _in("const_expert_alpha1", c_name="constExpertAlpha1Optional", optional=True),
                _in("const_expert_alpha2", c_name="constExpertAlpha2Optional", optional=True),
                _in("const_expert_v", c_name="constExpertVOptional", optional=True),
            ),
            outputs=(_out("x_out", c_name="xOut"),),
            attrs=(
                _attr("comm_op", "str"),
                _attr("tokens"),
                _attr("hidden_dim"),
                _attr("world_size", required=True),
                _attr("top_k"),
                _attr("moe_expert_num"),
                _attr("comm_quant_mode", "str"),
                _attr("comm_alg", "str"),
            ),
        ),
        AbiSignatureTemplate(
            abi_id="aclnnMegaMoe",
            family="moe_transport",
            ecosystem="hccl",
            aliases=("cann_ops_transformer.ops.mega_moe",),
            inputs=(_in("x"), _in("expert_ids", "index"), _in("w1", "weight"), _in("w2", "weight")),
            outputs=(_out("out"),),
            attrs=(_attr("comm_op", "str"), _attr("tokens"), _attr("hidden_dim"), _attr("world_size", required=True), _attr("top_k")),
        ),
    )


def _triton_templates() -> tuple[AbiSignatureTemplate, ...]:
    triton_simple_specs: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
        ("_layer_norm_fwd_1pass_kernel_npu", "norm", ("x", "gamma", "residual"), ("y",)),
        ("fused_gdn_gating_kernel", "linear_attention", ("g", "a_log", "dt_bias"), ("g_out",)),
        ("l2norm_fwd_kernel2_loop", "linear_attention", ("x",), ("y",)),
        ("split_qkv_rmsnorm_mrope_kernel", "attention", ("qkv", "q_gamma", "k_gamma", "cos_sin"), ("q", "k", "v")),
        ("vllm_ascend.ops.triton.kda.kda.chunk_kda", "linear_attention", ("q", "k", "v", "g", "beta"), ("out", "final_state")),
        ("_triton_rope_siso", "rotary", ("x", "cos", "sin"), ("out",)),
        ("_swiglustep_kernel", "vector", ("x",), ("y",)),
        ("_flash_attention_gate_kernel", "attention", ("q", "gate"), ("out",)),
        ("_minimax_qknorm_rope_cache_kernel", "attention", ("qkv", "q_gamma", "k_gamma", "cos", "sin", "kv_cache"), ("q", "kv_cache_out")),
        ("_qsa_rmsnorm_mrope_kernel", "attention", ("qkv", "q_gamma", "k_gamma", "cos", "sin"), ("q", "k", "v")),
        ("_split_qkv_norm_rope_192_kernel", "attention", ("qkv", "q_gamma", "k_gamma", "cos", "sin"), ("q", "k", "v")),
        ("_engram_int8_gather_dequant_kernel", "hyper_connections", ("table", "indices", "scales"), ("out",)),
        ("_hc_combine_norm_kernel", "hyper_connections", ("x", "residual", "gamma"), ("out",)),
        ("_hc_gate_mix_kernel", "hyper_connections", ("x", "gate"), ("out",)),
        ("_ple_conv_kernel", "hyper_connections", ("x", "weight"), ("out",)),
        ("_ple_conv_writeback_kernel", "hyper_connections", ("x", "state"), ("out",)),
        ("_build_keypool_metadata_kernel", "sparse_indexer", ("seq_lens", "block_table"), ("metadata",)),
        ("_cache_update_kernel", "cache_store", ("src", "dst", "slot_mapping"), ("dst_out",)),
        ("_commit_gdn_state_kernel", "linear_attention", ("state", "indices"), ("state_out",)),
        ("_compress_qsa_groups_kernel", "sparse_indexer", ("x",), ("out",)),
        ("_copy_pcp_kv_cache_kernel", "cache_store", ("src_cache", "dst_cache", "indices"), ("dst_cache_out",)),
        ("_fused_dcp_lse_combine_kernel", "attention", ("out", "lse"), ("combined_out",)),
        ("_gather_initial_states_kernel", "linear_attention", ("states", "indices"), ("out",)),
        ("_gdn_recoverssm_verify_kernel", "linear_attention", ("state", "tokens"), ("out",)),
        ("_kda_recoverssm_verify_kernel", "linear_attention", ("state", "tokens"), ("out",)),
        ("_normalize_dcp_candidates", "sparse_indexer", ("scores",), ("norm_scores",)),
        ("_pack_candidates", "sparse_indexer", ("indices", "scores"), ("packed",)),
        ("_pack_dcp_output_lse_batched_kernel", "attention", ("out", "lse"), ("packed",)),
        ("_pack_dcp_output_lse_kernel", "attention", ("out", "lse"), ("packed",)),
        ("_pack_qsa_group_indices_kernel", "sparse_indexer", ("indices",), ("packed",)),
        ("_pack_token_peer", "cache_store", ("tokens", "peers"), ("packed",)),
        ("_pool_kernel", "cache_store", ("x",), ("out",)),
        ("_prepare_commit_plan_kernel", "linear_attention", ("seq_lens",), ("plan",)),
        ("_prepare_local_sort_inputs", "sparse_indexer", ("scores",), ("inputs",)),
        ("_prepare_nonempty_keypool_inputs_kernel", "sparse_indexer", ("seq_lens",), ("inputs",)),
        ("_q_gather_prep_head_major_kernel", "attention", ("q", "indices"), ("q_out",)),
        ("_remap_sort", "sparse_indexer", ("indices",), ("remapped",)),
        ("_store_qsa_rows_kernel", "sparse_indexer", ("rows", "indices"), ("out",)),
        ("_write_keypool_caches_kernel", "sparse_indexer", ("keys", "cache", "indices"), ("cache_out",)),
    )
    items: list[AbiSignatureTemplate] = [
        AbiSignatureTemplate(
            abi_id="triton::matmul",
            family="matrix",
            ecosystem="triton",
            aliases=("triton_matmul",),
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="triton::flash_attn",
            family="attention",
            ecosystem="triton",
            aliases=("triton_flash_attn",),
            inputs=(_in("query"), _in("key"), _in("value"), _in("block_table", "block_table", optional=True)),
            outputs=(_out("attention_out"), _out("softmax_lse", "workspace", optional=True)),
            attrs=(_attr("input_layout", "str", required=True), _attr("num_heads", required=True), _attr("num_kv_heads"), _attr("head_dim", required=True), _attr("scale_value", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="triton::rmsnorm",
            family="norm",
            ecosystem="triton",
            inputs=(_in("x"), _in("gamma")),
            outputs=(_out("y"),),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("epsilon", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="triton::swiglu",
            family="vector",
            ecosystem="triton",
            inputs=(_in("x"),),
            outputs=(_out("y"),),
            attrs=(_attr("rows"), _attr("intermediate_dim"), _attr("dim")),
        ),
    ]
    for abi_id, family, ins, outs in triton_simple_specs:
        items.append(
            AbiSignatureTemplate(
                abi_id=abi_id,
                family=family,
                ecosystem="triton",
                inputs=tuple(_in(name, optional=(idx > 0 and family == "norm")) for idx, name in enumerate(ins)),
                outputs=tuple(_out(name) for name in outs),
                attrs=(_attr("rows"), _attr("hidden_dim")) if family == "norm" else (),
            )
        )
    return tuple(items)


def _tilelang_pto_catlass_fla_ascendc_templates() -> tuple[AbiSignatureTemplate, ...]:
    return (
        # TileLang
        AbiSignatureTemplate(
            abi_id="tilelang_dsl.mixed_quant_sparse_flash_mla",
            family="mla",
            ecosystem="tilelang",
            aliases=("tilelang::sparse_mla",),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table"),
                _in("seq_lens", "seq_lens"),
                _in("topk_indices", "index", optional=True),
                _in("kv_scale", "scale", optional=True),
            ),
            outputs=(_out("attention_out"), _out("softmax_lse", "workspace", optional=True)),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("kv_lora_rank"), _attr("qk_rope_head_dim"), _attr("top_k"), _attr("block_size"), _attr("scale_value", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="tilelang::flash_attn",
            family="attention",
            ecosystem="tilelang",
            inputs=(_in("query"), _in("key"), _in("value")),
            outputs=(_out("attention_out"),),
            attrs=(_attr("input_layout", "str", required=True), _attr("num_heads", required=True), _attr("head_dim", required=True), _attr("scale_value", "float", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="tilelang::gemm",
            family="matrix",
            ecosystem="tilelang",
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True)),
        ),
        # PTO
        AbiSignatureTemplate(
            abi_id="pto::flash_mla",
            family="mla",
            ecosystem="pto",
            aliases=("pto::sparse_mla", "pto::paged_mla"),
            inputs=(
                _in("query"),
                _in("kv_cache", "kv_cache"),
                _in("block_table", "block_table"),
                _in("seq_lens", "seq_lens"),
                _in("topk_indices", "index", optional=True),
            ),
            outputs=(_out("attention_out"), _out("softmax_lse", "workspace", optional=True)),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("kv_lora_rank"), _attr("qk_rope_head_dim"), _attr("top_k"), _attr("block_size"), _attr("scale_value", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="pto::matmul",
            family="matrix",
            ecosystem="pto",
            inputs=(_in("x1"), _in("x2")),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="AdaBlockSparseAttention",
            family="diffusion",
            ecosystem="pto",
            aliases=("aclnnAdaBlockSparseAttention", "EagleBlockSparseAttention", "aclnnEagleBlockSparseAttention", "EagleQuantBlockSparseAttention", "aclnnEagleQuantBlockSparseAttention"),
            inputs=(_in("query"), _in("key"), _in("value"), _in("block_mask", "index", optional=True)),
            outputs=(_out("attention_out"),),
            attrs=(_attr("tokens"), _attr("num_heads"), _attr("head_dim"), _attr("block_size"), _attr("scale_value", "float")),
        ),
        AbiSignatureTemplate(
            abi_id="RmsNormRopeConcatFused",
            family="diffusion",
            ecosystem="pto",
            aliases=("aclnnNormRopeConcat",),
            inputs=(_in("x"), _in("gamma", "weight"), _in("cos"), _in("sin")),
            outputs=(_out("out"),),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("head_dim")),
        ),
        AbiSignatureTemplate(
            abi_id="QuantFourOverSixA5",
            family="quant",
            ecosystem="pto",
            aliases=("aclnnQuantFourOverSixA5V2",),
            inputs=(_in("x"),),
            outputs=(_out("y"), _out("scale", "scale")),
            attrs=(_attr("rows"), _attr("hidden_dim"), _attr("scale_group_size")),
        ),
        AbiSignatureTemplate(
            abi_id="cann_ops_transformer.ops.quant_flash_attn",
            family="attention",
            ecosystem="pto",
            aliases=("aclnnQuantFlashAttn",),
            inputs=(_in("query"), _in("key"), _in("value"), _in("scale", "scale", optional=True)),
            outputs=(_out("attention_out"),),
            attrs=(_attr("num_heads"), _attr("head_dim"), _attr("scale_value", "float")),
        ),
        # CATLASS
        AbiSignatureTemplate(
            abi_id="catlass_grouped_gemm_bf16",
            family="grouped_moe",
            ecosystem="catlass",
            aliases=("catlass::gemm::BlockMmad",),
            inputs=(_in("x"), _in("weight", "weight"), _in("group_list", "group_list")),
            outputs=(_out("out"),),
            attrs=(_attr("tokens"), _attr("num_experts"), _attr("k"), _attr("n"), _attr("transpose_b", "bool", required=True), _attr("group_list_type", required=True)),
        ),
        AbiSignatureTemplate(
            abi_id="catlass_epilogue_dual_level_quant_mx",
            family="matrix",
            ecosystem="catlass",
            aliases=("Catlass::Epilogue::Block::BlockQuantDualLevelMx", "catlass::gemm_mx"),
            inputs=(_in("x1"), _in("x2"), _in("scale_a", "scale"), _in("scale_b", "scale")),
            outputs=(_out("out"), _out("scale_out", "scale", optional=True)),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True), _attr("quant_mode", "str"), _attr("group_size")),
        ),
        AbiSignatureTemplate(
            abi_id="CatlassMatmulAddFfn",
            family="matrix",
            ecosystem="catlass",
            aliases=("aclnnEagleFfnV2",),
            inputs=(_in("x"), _in("w1", "weight"), _in("w2", "weight"), _in("residual", optional=True)),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k")),
        ),
        # FLA-NPU
        AbiSignatureTemplate(
            abi_id="fla_npu_stable.npu_chunk_kda_fwd",
            family="linear_attention",
            ecosystem="fla_npu",
            aliases=("fla_npu_stable::npu_chunk_kda_fwd", "fla_npu::chunk_gated_delta_rule", "fla_npu::fused_recurrent_gdn"),
            inputs=(_in("q"), _in("k"), _in("v"), _in("g"), _in("beta"), _in("initial_state", "kv_cache", optional=True), _in("cu_seqlens", "seq_lens", optional=True)),
            outputs=(_out("out"), _out("final_state", "kv_cache")),
            attrs=(_attr("num_k_heads"), _attr("num_v_heads"), _attr("head_k_dim"), _attr("head_v_dim"), _attr("chunk_size"), _attr("kda_caller_abi", "str")),
        ),
        # Standalone AscendC
        AbiSignatureTemplate(
            abi_id="ascendc::deep_gemm",
            family="matrix",
            ecosystem="ascendc",
            aliases=("deep_gemm", "DeepGemm"),
            inputs=(_in("x1"), _in("x2"), _in("scale_a", "scale", optional=True), _in("scale_b", "scale", optional=True), _in("group_list", "group_list", optional=True)),
            outputs=(_out("out"),),
            attrs=(_attr("m"), _attr("n"), _attr("k"), _attr("transpose_b", "bool", required=True), _attr("quant_mode", "str"), _attr("group_size")),
        ),
        AbiSignatureTemplate(
            abi_id="ascendc::deepep_dispatch",
            family="moe_transport",
            ecosystem="ascendc",
            aliases=("deepep_dispatch",),
            inputs=(_in("x"), _in("expert_ids", "index"), _in("scales", "scale", optional=True)),
            outputs=(_out("expand_x"), _out("dynamic_scales", "scale", optional=True), _out("expand_idx", "index"), _out("ep_recv_counts", "workspace")),
            attrs=(_attr("comm_op", "str"), _attr("tokens"), _attr("hidden_dim"), _attr("world_size", required=True), _attr("top_k"), _attr("comm_quant_mode", "str")),
        ),
        AbiSignatureTemplate(
            abi_id="ascendc::deepep_combine",
            family="moe_transport",
            ecosystem="ascendc",
            aliases=("deepep_combine",),
            inputs=(_in("expand_x"), _in("expert_ids", "index"), _in("expand_idx", "index"), _in("ep_send_counts", "workspace"), _in("expert_scales", "scale")),
            outputs=(_out("x"),),
            attrs=(_attr("comm_op", "str"), _attr("tokens"), _attr("hidden_dim"), _attr("world_size", required=True), _attr("top_k"), _attr("comm_quant_mode", "str")),
        ),
        AbiSignatureTemplate(
            abi_id="ascendc::megamoe",
            family="moe_transport",
            ecosystem="ascendc",
            aliases=("megamoe",),
            inputs=(_in("x"), _in("expert_ids", "index"), _in("w1", "weight"), _in("w2", "weight")),
            outputs=(_out("out"),),
            attrs=(_attr("comm_op", "str"), _attr("tokens"), _attr("hidden_dim"), _attr("world_size", required=True), _attr("top_k")),
        ),
    )


ECOSYSTEM_TEMPLATE_BUILDERS: dict[str, Callable[[], tuple[AbiSignatureTemplate, ...]]] = {
    "cann_aclnn_matrix_moe": _cann_aclnn_matrix_and_moe_templates,
    "cann_aclnn_attention_mla": _cann_aclnn_attention_and_mla_templates,
    "cann_aclnn_norm_quant": _cann_aclnn_norm_quant_and_vector_templates,
    "torch_npu": _torch_npu_templates,
    "vllm_ascend_csrc": _vllm_ascend_csrc_templates,
    "hccl": _hccl_templates,
    "triton": _triton_templates,
    "tilelang_pto_catlass_fla_ascendc": _tilelang_pto_catlass_fla_ascendc_templates,
}


def build_abi_registry(
    *template_groups: Iterable[AbiSignatureTemplate],
) -> AbiSignatureRegistry:
    """Assemble an ``AbiSignatureRegistry`` from modular template packs."""
    all_templates: list[AbiSignatureTemplate] = []
    for group in template_groups:
        all_templates.extend(group)
    return AbiSignatureRegistry(all_templates)


def default_abi_registry() -> AbiSignatureRegistry:
    """Build the default 10-ecosystem canonical ABI signature registry."""
    return build_abi_registry(*(builder() for builder in ECOSYSTEM_TEMPLATE_BUILDERS.values()))


DEFAULT_ABI_REGISTRY: AbiSignatureRegistry = default_abi_registry()


def register_abi_templates(
    templates: Iterable[AbiSignatureTemplate],
    *,
    registry: AbiSignatureRegistry | None = None,
) -> AbiSignatureRegistry:
    """Return an updated registry containing ``templates`` (never mutating in place)."""
    base = DEFAULT_ABI_REGISTRY if registry is None else registry
    return base.with_templates(templates)


def lookup_abi_signature(
    op_type: str | None = None,
    name: str | None = None,
    task_type: str | None = None,
    *,
    registry: AbiSignatureRegistry | None = None,
) -> AbiSignatureTemplate | None:
    """Resolve an operator symbol/op_type against the canonical ABI signature registry."""
    reg = DEFAULT_ABI_REGISTRY if registry is None else registry
    return reg.resolve(op_type=op_type, name=name, task_type=task_type)


__all__ = [
    "AbiArityVariant",
    "AbiAttrTemplate",
    "AbiSignatureRegistry",
    "AbiSignatureTemplate",
    "AbiSlotTemplate",
    "CallsiteFixedAttr",
    "DEFAULT_ABI_REGISTRY",
    "ECOSYSTEM_TEMPLATE_BUILDERS",
    "EXECUTION_CORE_NAMES",
    "build_abi_registry",
    "default_abi_registry",
    "lookup_abi_signature",
    "register_abi_templates",
]
