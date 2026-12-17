# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Modular per-ecosystem ABI signature packs grounded in upstream Ascend sources.

[Role]
  Aggregate all disjoint per-ecosystem signature packs (``SIG-01``..``SIG-10``,
  empirical CANN/Triton/DSA/MTP/AICPU packs) into ``ECOSYSTEM_PACK_BUILDERS``
  for ``abi_signatures.py``.

[Invariants]
  * Pure stdlib + relative imports from sibling ``abi_registry`` packs.
  * Every ``abi_id`` across all packs is unique.

[Timeouts & Locks]
  Import-time tuple assembly only; no waits, timers, or locks.

[Side-Effect Policy]
  No filesystem I/O or global mutation.
"""

from __future__ import annotations

from collections.abc import Callable

from ..abi_signature_types import AbiSignatureRegistry, AbiSignatureTemplate
from .aicpu_runtime_ops import TEMPLATES as AICPU_RUNTIME_OPS_TEMPLATES
from .cann_attention_mla import TEMPLATES as CANN_ATTENTION_MLA_TEMPLATES
from .cann_empirical_ops import TEMPLATES as CANN_EMPIRICAL_OPS_TEMPLATES
from .cann_empirical_ops_ext import TEMPLATES as CANN_EMPIRICAL_OPS_EXT_TEMPLATES
from .cann_empirical_tail import TEMPLATES as CANN_EMPIRICAL_TAIL_TEMPLATES
from .cann_extended_ops import REUSED_TEMPLATES, SUPER_KERNEL_PATTERN
from .cann_extended_ops import TEMPLATES as CANN_EXTENDED_OP_TEMPLATES
from .cann_gemm_moe import TEMPLATES as CANN_GEMM_MOE_TEMPLATES
from .cann_linear_conv import TEMPLATES as CANN_LINEAR_CONV_TEMPLATES
from .cann_norm_quant_vec import TEMPLATES as CANN_NORM_QUANT_VEC_TEMPLATES
from .catlass_ascendc import TEMPLATES as CATLASS_ASCENDC_TEMPLATES
from .fla_npu_torch_npu import TEMPLATES as FLA_NPU_TORCH_NPU_TEMPLATES
from .hccl_mc2 import P2P_CAPTURE_PREFIXES
from .hccl_mc2 import TEMPLATES as HCCL_MC2_TEMPLATES
from .tilelang_pto import TEMPLATES as TILELANG_PTO_TEMPLATES
from .triton_kernels import TEMPLATES as TRITON_KERNELS_TEMPLATES
from .triton_kv_mtp import TEMPLATES as TRITON_KV_MTP_TEMPLATES
from .triton_state_dsa import TEMPLATES as TRITON_STATE_DSA_TEMPLATES
from .vllm_ascend_csrc import TEMPLATES as VLLM_ASCEND_CSRC_TEMPLATES

ECOSYSTEM_PACK_BUILDERS: dict[str, Callable[[], tuple[AbiSignatureTemplate, ...]]] = {
    "cann_gemm_moe": lambda: CANN_GEMM_MOE_TEMPLATES,
    "cann_attention_mla": lambda: CANN_ATTENTION_MLA_TEMPLATES,
    "cann_linear_conv": lambda: CANN_LINEAR_CONV_TEMPLATES,
    "cann_norm_quant_vec": lambda: CANN_NORM_QUANT_VEC_TEMPLATES,
    "hccl_mc2": lambda: HCCL_MC2_TEMPLATES,
    "vllm_ascend_csrc": lambda: VLLM_ASCEND_CSRC_TEMPLATES,
    "triton_kernels": lambda: TRITON_KERNELS_TEMPLATES,
    "triton_kv_mtp": lambda: TRITON_KV_MTP_TEMPLATES,
    "triton_state_dsa": lambda: TRITON_STATE_DSA_TEMPLATES,
    "tilelang_pto": lambda: TILELANG_PTO_TEMPLATES,
    "catlass_ascendc": lambda: CATLASS_ASCENDC_TEMPLATES,
    "fla_npu_torch_npu": lambda: tuple(t for t in FLA_NPU_TORCH_NPU_TEMPLATES if t not in REUSED_TEMPLATES),
    "cann_empirical_ops": lambda: tuple(t for t in CANN_EMPIRICAL_OPS_TEMPLATES if t not in REUSED_TEMPLATES),
    "cann_empirical_ops_ext": lambda: CANN_EMPIRICAL_OPS_EXT_TEMPLATES,
    "cann_empirical_tail": lambda: CANN_EMPIRICAL_TAIL_TEMPLATES,
    "cann_extended_ops": lambda: CANN_EXTENDED_OP_TEMPLATES,
    "aicpu_runtime_ops": lambda: AICPU_RUNTIME_OPS_TEMPLATES,
}


def resolve_captured_signature(
    registry: AbiSignatureRegistry,
    *,
    op_type: str | None,
    name: str | None,
    task_type: str | None = None,
) -> AbiSignatureTemplate | None:
    """Resolve capture instance names and declared operator aliases."""
    for value in (name, op_type, task_type):
        if value is None:
            continue
        label = value.strip()
        if SUPER_KERNEL_PATTERN.fullmatch(label):
            return registry.get("SuperKernel")
        for prefix, abi_id in P2P_CAPTURE_PREFIXES:
            if label.lower().startswith(prefix):
                return registry.get(abi_id)
        if label.lower() in {"quantbatchmatmulv5", "aclnnquantbatchmatmulv5"}:
            return registry.get("aclnnQuantMatmulV5")
        if "<" in label:
            stem = registry.resolve(name=label.partition("<")[0])
            if stem is not None and stem.ecosystem == "catlass":
                return stem
    match = registry.resolve(op_type=op_type, name=name, task_type=task_type)
    if match is not None:
        return match
    if op_type:
        # The exporter also emits the CANN Type without its API prefix.
        return registry.resolve(name=f"aclnn{op_type.strip()}")
    return None


def all_registry_templates() -> tuple[AbiSignatureTemplate, ...]:
    """Return concatenated canonical templates across all ecosystem packs."""
    items: list[AbiSignatureTemplate] = []
    for builder in ECOSYSTEM_PACK_BUILDERS.values():
        items.extend(builder())
    return tuple(items)


__all__ = [
    "AICPU_RUNTIME_OPS_TEMPLATES",
    "CANN_ATTENTION_MLA_TEMPLATES",
    "CANN_EMPIRICAL_OPS_EXT_TEMPLATES",
    "CANN_EMPIRICAL_OPS_TEMPLATES",
    "CANN_EMPIRICAL_TAIL_TEMPLATES",
    "CANN_EXTENDED_OP_TEMPLATES",
    "CANN_GEMM_MOE_TEMPLATES",
    "CANN_LINEAR_CONV_TEMPLATES",
    "CANN_NORM_QUANT_VEC_TEMPLATES",
    "CATLASS_ASCENDC_TEMPLATES",
    "ECOSYSTEM_PACK_BUILDERS",
    "FLA_NPU_TORCH_NPU_TEMPLATES",
    "HCCL_MC2_TEMPLATES",
    "TILELANG_PTO_TEMPLATES",
    "TRITON_KERNELS_TEMPLATES",
    "TRITON_KV_MTP_TEMPLATES",
    "TRITON_STATE_DSA_TEMPLATES",
    "VLLM_ASCEND_CSRC_TEMPLATES",
    "all_registry_templates",
]
