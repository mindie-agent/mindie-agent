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
from collections.abc import Iterable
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
    ("hcom_allgatherv_", "HcclAllGatherV"),
    ("hcom_allgather_", "HcclAllGather"),
    ("hcom_reducescatter_", "HcclReduceScatter"),
    ("hcom_alltoallv_", "HcclAlltoAllV"),
    ("hcom_alltoall_", "HcclAlltoAll"),
)

_HCCL_INSTANCE_SUFFIX_RE = re.compile(r"_\d+_\d+_\d+$")
_CANN_HIGH_PERF_SUFFIX_RE = re.compile(r"_[0-9a-fA-F]{32}_high_performance_\d+$")
_AUX_SUBKERNEL_OVERRIDE_NAMES: frozenset[str] = frozenset(
    {"MemSet", "AsStrided", "IndexCheck", "LinearIndex", "GatherV2"}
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
            if (
                variant.input_count == input_count
                and (
                    variant.output_count is None
                    or output_count is None
                    or variant.output_count == output_count
                )
                and variant.output_names
            ):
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
        op_type_clean = (op_type or "").strip()
        for raw in (name, op_type, task_type):
            if not raw:
                continue
            text = raw.strip()
            if not text or text.upper() in EXECUTION_CORE_NAMES:
                continue
            candidates.append(text)
            hp_stem = _CANN_HIGH_PERF_SUFFIX_RE.sub("", text)
            if hp_stem != text and hp_stem:
                candidates.append(hp_stem)
            hccl_stem = _HCCL_INSTANCE_SUFFIX_RE.sub("", text)
            if hccl_stem != text and (
                hccl_stem.lower().startswith("hcom_") or hccl_stem.endswith("AicpuKernel")
            ):
                candidates.append(hccl_stem)
            if "_" in text:
                head = text.split("_", 1)[0]
                if head.lower().startswith("aclnn"):
                    tail = text.rsplit("_", 1)[-1]
                    if (
                        op_type_clean in _AUX_SUBKERNEL_OVERRIDE_NAMES
                        and self._lookup_exact(op_type_clean) is not None
                    ):
                        candidates.append(op_type_clean)
                    elif (
                        tail in _AUX_SUBKERNEL_OVERRIDE_NAMES
                        and self._lookup_exact(tail) is not None
                    ):
                        candidates.append(tail)
                    candidates.append(head)
            for stem in (text, hccl_stem):
                low = stem.lower()
                for prefix, target_id in _HCCL_COLLECTIVE_PREFIXES:
                    if low.startswith(prefix) or low == prefix.rstrip("_"):
                        candidates.append(target_id)
        for cand in candidates:
            hit = self._lookup_exact(cand)
            if hit is not None:
                return hit
        return None



def build_abi_registry(
    *template_groups: Iterable[AbiSignatureTemplate],
) -> AbiSignatureRegistry:
    """Assemble an ``AbiSignatureRegistry`` from modular template packs."""
    all_templates: list[AbiSignatureTemplate] = []
    for group in template_groups:
        all_templates.extend(group)
    return AbiSignatureRegistry(all_templates)


from .abi_registry import ECOSYSTEM_PACK_BUILDERS as ECOSYSTEM_TEMPLATE_BUILDERS  # noqa: E402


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
