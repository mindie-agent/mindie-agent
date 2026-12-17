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

from collections.abc import Iterable

from .abi_registry import ECOSYSTEM_PACK_BUILDERS as ECOSYSTEM_TEMPLATE_BUILDERS
from .abi_signature_types import (
    EXECUTION_CORE_NAMES,
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureRegistry,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
    build_abi_registry,
)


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
