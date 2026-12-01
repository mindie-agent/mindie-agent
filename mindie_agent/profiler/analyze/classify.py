# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic semantic-block and execution-engine classification.

[Role]
  Map every kernel/communication event to exactly one of the six event
  blocks (Attention, MoE, Comm, Norm, Copy_Layout, Unclassified) and to a
  separate execution engine (aic / aiv / mix / aicpu / hccl / host).  The
  engine is a hardware execution fact, never a resource-bottleneck verdict.

[Invariants]
  * Classification is pure and order-independent; every event receives a
    block, an engine, and a human-readable mapping rule.
  * ``execution_engine`` and ``bound_family`` are orthogonal.  ``bound_family``
    stays ``unknown`` unless a caller later binds measured PMU/wait evidence;
    an AIC/AIV engine string alone never becomes ``cube_bound``/``vector_bound``.
  * Fused MoE communication kernels are MoE, not Comm, so their AIV work is
    not counted twice as exposed communication.
  * A missing/blank name is Unclassified, never a fabricated category.
  * Token lists below are the compact, source-verified subset of the old
    ``kernel_signatures.yaml``; they use no unverified database columns.

[Timeouts & Locks]
  Pure string matching, O(len(text)); no locks.

[Side-Effect Policy]
  No I/O and no mutation outside the returned frozen record.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

EVENT_BLOCKS: tuple[str, ...] = (
    "Attention",
    "MoE",
    "Comm",
    "Norm",
    "Copy_Layout",
    "Unclassified",
)
SEMANTIC_BLOCKS: tuple[str, ...] = EVENT_BLOCKS + ("Host_Gap",)
ALL_BLOCKS = SEMANTIC_BLOCKS
MODEL_BLOCKS = ("Attention", "FFN", "Norm", "Comm", "Copy_Layout", "Unclassified")
EXECUTION_ENGINES: tuple[str, ...] = ("aic", "aiv", "mix", "aicpu", "sdma", "hccl", "host", "unknown")
MAPPING_RULES = {
    "Attention": "op_name_prefix+layer_scope",
    "MoE": "grouped_matmul+dispatch_combine",
    "Comm": "hccl_communication_op",
    "Norm": "rmsnorm+layernorm",
    "Copy_Layout": "transdata+cast+d2d",
    "Host_Gap": "stream_idle_gap",
    "Unclassified": "residual_unmapped",
}

_ATTENTION = (
    "flashattention", "fusedinferattentionscore", "pagedattention",
    "sparseattn", "sparseflash", "mla", "mlaprolog", "mlapreprocess",
    "lightningindex", "compressor", "kvrmsnormropecache", "attention",
    "causalconv", "gdn", "mamba", "deltanet", "qkv", "sharedkv",
    "gateddeltarule", "chunkkda", "recurrentkda", "fusedrecurrentkda",
    "attnres", "pamla", "smla", "mqsmla", "megagdndecode",
    # CANN 9.2.x attention / indexer / KV-cache fused kernels & RoPE kernels.
    "keypool", "poolkeyindexer", "indexerquantcache", "kvcompress",
    "scatterpakvcache", "dynamicblockquant", "mixedquantsparseflashmla",
    "partialrotarymul", "rotarymul", "mlaprologv4weightnz",
    "tritonrope", "precomputerope", "interleaverope", "mrope", "applyrope", "rotary",
)
_MOE = (
    "groupedmatmul", "groupedmm", "gmm", "moe", "expert", "dispatch",
    "combine", "gating", "router", "topk", "swiglu",
    "groupmatmul", "quantgroupmatmul", "dispatchffncombine",
    "dispatchgmmcombine", "megamoe",
)
_FUSED_MOE_COMM = (
    "dispatchffncombine", "ffncombine", "dispatchgmmcombine",
    "moedistribute", "dispatchgmm", "combinegmm",
)
_COMM = (
    "hccl", "hcom", "allreduce", "allgather", "reducescatter", "alltoall",
    "broadcast", "sendrecv",
)
_NORM = (
    "rmsnorm", "layernorm", "l2norm", "normalization", "norm",
    "hcpre", "hcpost", "hcgatemix", "hccombine", "hyperconnection", "streammix",
    "foreachadd", "foreachmul", "foreachsub",
)
_COPY = (
    "transdata", "transpose", "cast", "copy", "concat", "reshape", "slice",
    "d2d", "memcpy", "gather", "scatter", "pad", "permute", "split", "view",
    "layout", "contiguous", "strided",
    "memset", "fill", "tensormove",
)
_QUANT_COPY = ("dynamicmxquant", "dynamicquant", "ascendquant", "quantize", "dequant")

_FOLD_RE = re.compile(r"[^a-z0-9]+")


def fold_text(value: str | None) -> str:
    return _FOLD_RE.sub("", (value or "").lower())


@dataclass(frozen=True, slots=True)
class Classification:
    block: str
    mapping_rule: str
    execution_engine: str
    bound_family: str
    is_comm: bool
    is_aicpu: bool


def _contains(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)


def _execution_engine(
    *,
    folded_core: str,
    folded_task_type: str,
    table: str,
    is_comm: bool,
    is_aicpu: bool,
) -> str:
    """Return the measured execution engine, independent of bottleneck evidence."""

    if table in {"PYTORCH_API", "CANN_API", "MSTX_EVENTS"}:
        return "host"
    if is_comm or "communication" in folded_core or "hccl" in folded_core:
        return "hccl"
    if is_aicpu or "aicpu" in folded_core or "ai_cpu" in folded_core or "aicpu" in folded_task_type:
        return "aicpu"
    if any(token in folded_core + folded_task_type for token in ("sdma", "memcpyasync")):
        return "sdma"
    if "mix" in folded_core or "mix" in folded_task_type:
        return "mix"
    if "vector" in folded_core or "aiv" in folded_core or "vector" in folded_task_type:
        return "aiv"
    if "core" in folded_core or "cube" in folded_core or "aic" in folded_core:
        return "aic"
    if "aic" in folded_task_type or "cube" in folded_task_type:
        return "aic"
    if "aiv" in folded_task_type or "vector" in folded_task_type:
        return "aiv"
    if "mix" in folded_task_type:
        return "mix"
    return "unknown"


@lru_cache(maxsize=2048)
def classify_event(
    *,
    name: str,
    op_type: str = "",
    task_type: str = "",
    core: str = "",
    table: str = "",
    transport: str = "",
) -> Classification:
    """Classify one event using only its exported string fields."""

    text = fold_text(" ".join((name, op_type, task_type, core)))
    folded_core = fold_text(core)
    folded_task_type = fold_text(task_type)
    is_aicpu = "aicpu" in text or "ai_cpu" in folded_core
    is_comm_source = (
        table == "COMMUNICATION_OP"
        or table == "COMMUNICATION_SCHEDULE_TASK_INFO"
        or "communication" in folded_core
        or "hccl" in folded_core
        or bool(transport)
    )
    is_fused_moe = _contains(text, _FUSED_MOE_COMM)
    explicit_collective = any(
        fold_text(value).startswith(("moedistributedispatch", "moedistributecombine"))
        or fold_text(value) in {"send", "recv", "receive"}
        for value in (name, op_type)
    )
    is_comm = bool(
        is_comm_source
        or explicit_collective
        or _contains(text, _COMM)
        or (op_type.lower().startswith("hcom") if op_type else False)
    )
    if is_fused_moe and not (is_comm_source or explicit_collective):
        is_comm = False

    if is_comm:
        block, rule = "Comm", (MAPPING_RULES["Comm"] if is_comm_source else "collective_operator_name")
    elif not text:
        block, rule = "Unclassified", MAPPING_RULES["Unclassified"]
    elif _contains(text, ("gdn", "chunkkda", "recurrentkda", "fusedrecurrentkda", "fusedkda", "kdagat", "gateddeltarule", "deltanet", "mamba", "causalconv")):
        block, rule = "Attention", MAPPING_RULES["Attention"]
    # Hyper-connection combines belong to Norm and contain the generic MoE token.
    elif is_fused_moe or _contains(text.replace("hccombine", " "), _MOE):
        block, rule = "MoE", MAPPING_RULES["MoE"]
    elif _contains(text, _ATTENTION) or (
        "rope" in text and not any(fp in text for fp in ("proper", "europe", "interoper"))
    ):
        block, rule = "Attention", MAPPING_RULES["Attention"]
    elif _contains(text, _NORM):
        block, rule = "Norm", MAPPING_RULES["Norm"]
    elif _contains(text, _COPY) or (
        _contains(text, _QUANT_COPY) and "matmul" not in text and "gemm" not in text
    ):
        block, rule = "Copy_Layout", MAPPING_RULES["Copy_Layout"]
    else:
        block, rule = "Unclassified", MAPPING_RULES["Unclassified"]

    return Classification(
        block=block,
        mapping_rule=rule,
        execution_engine=_execution_engine(
            folded_core=folded_core,
            folded_task_type=folded_task_type,
            table=table,
            is_comm=is_comm,
            is_aicpu=is_aicpu,
        ),
        # No PMU/wait/AICPU evidence is available at classification time.
        bound_family="unknown",
        is_comm=is_comm,
        is_aicpu=is_aicpu,
    )


_PATTERNS = (
    ("Norm", ("pow", "reducemean", "add", "rsqrt", "mul")),
    ("Attention", ("batchmatmul", "softmax", "batchmatmul")),
    ("FFN", ("matmul", "silu", "mul", "matmul")),
    ("FFN", ("matmul", "swiglu", "matmul")),
    ("FFN", ("matmul", "geglu", "matmul")),
    ("FFN", ("matmul", "silu", "matmul")),
    ("FFN", ("matmul", "gelu", "matmul")),
    ("FFN", ("matmul", "mul", "matmul")),
)
_FAMILIES = (
    "batchmatmul", "matmul", "softmax", "reducemean", "rsqrt",
    "swiglu", "geglu", "silu", "swish", "gelu", "pow", "add", "mul",
)


def operator_family(event) -> str:
    for value in (event.op_type, event.name):
        text = fold_text(value)
        if text.startswith("aclnnop"):
            text = text[7:]
        elif text.startswith("aclnn"):
            text = text[5:]
        raw_lower = (value or "").strip().lower()
        for family in _FAMILIES:
            if family == "mul":
                if (
                    text in {"mul", "muls"}
                    or text.startswith(("mulaicore", "mulv", "mulmul"))
                    or raw_lower.startswith(("aclnnmul_", "aclnn_mul_"))
                ):
                    return "mul"
                continue
            if text.startswith(family):
                return "silu" if family == "swish" else family
        if (
            text.startswith(("quantmatmul", "quantbatchmatmul", "weightquantmatmul", "weightquantbatchmatmul", "mmmatmul"))
            or text == "mm"
            or "gemm" in text
            or raw_lower.startswith(("aclnnmm_", "aclnn_mm_"))
            or ("matmul" in text and "batchmatmul" not in text and "group" not in text and "transpose" not in text)
        ):
            return "matmul"
    return ""


def model_block(block: str) -> str:
    return "FFN" if block == "MoE" else block


def _finalize_pending(member):
    if member.block == "Unclassified" and not member.in_ffn_pattern and operator_family(member) in {"matmul", "mul"}:
        member.in_ffn_pattern = True
    return member


def classify_ordered(events):
    """Classify a chronological stream with bounded operator-pattern lookahead."""
    pending = deque()
    compute_pending = deque(maxlen=10)
    for event in events:
        result = classify_event(
            name=event.name, op_type=event.op_type, task_type=event.task_type,
            core=event.core, table=event.table,
            transport=str(event.locator.get("transport") or ""),
        )
        event.block = result.block
        event.mapping_rule = result.mapping_rule
        event.execution_engine = result.execution_engine
        event.bound_family = result.bound_family
        event.is_comm = result.is_comm
        event.is_aicpu = result.is_aicpu
        event.in_ffn_pattern = False
        pending.append(event)
        if event.is_comm:
            compute_pending.clear()
            while pending:
                yield _finalize_pending(pending.popleft())
            continue
        if event.block != "Copy_Layout":
            family_now = operator_family(event)
            compute_pending.append((event, family_now))
            for block, pattern in _PATTERNS:
                if len(pattern) > len(compute_pending) or compute_pending[-1][1] != pattern[-1]:
                    continue
                tail = list(compute_pending)[-len(pattern):]
                if tuple(family for _, family in tail) != pattern:
                    continue
                region = tail
                if block == "Attention":
                    region = list(reversed(list(compute_pending)[:-len(pattern)]))
                    projections = []
                    for previous, family in region:
                        if (family != "matmul" or previous.block not in {"Attention", "Unclassified"}
                                or previous.in_ffn_pattern):
                            break
                        projections.append((previous, family))
                    region = projections + tail
                for member, _ in region:
                    if member.block != "Unclassified" or member.in_ffn_pattern:
                        continue
                    if block == "FFN":
                        member.in_ffn_pattern = True
                    else:
                        member.block = block
                        member.mapping_rule = "ordered_operator_pattern"
                break
            if event.block == "Attention" and len(compute_pending) > 1:
                for previous, family in list(reversed(list(compute_pending)[:-1]))[:3]:
                    if (
                        family != "matmul"
                        or previous.block != "Unclassified"
                        or previous.in_ffn_pattern
                    ):
                        break
                    previous.block = "Attention"
                    previous.mapping_rule = "ordered_operator_pattern"
            if (
                len(compute_pending) > 1
                and compute_pending[-2][0].block == "Attention"
                and (
                    (compute_pending[-2][0].mapping_rule == "ordered_operator_pattern" and compute_pending[-2][1] == "batchmatmul")
                    or compute_pending[-2][1] == ""
                )
                and compute_pending[-1][1] == "matmul"
                and event.block == "Unclassified"
                and not event.in_ffn_pattern
            ):
                event.block = "Attention"
                event.mapping_rule = "ordered_operator_pattern"
        if len(pending) > 16:
            yield _finalize_pending(pending.popleft())
    while pending:
        yield _finalize_pending(pending.popleft())


def apply(events: list) -> None:
    """Classify events in place without reordering the caller's list."""
    for _ in classify_ordered(sorted(events, key=lambda event: (event.start_ns, event.end_ns))):
        pass
