# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project the canonical CANN taxonomy onto profiler accounting blocks."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache

from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.cann_op_taxonomy import CannOpFamily, classify_cann_op
from mindie_agent.profiler.sources.comm_normalize import (
    CommEventRole,
    classify_comm_event_role,
    parse_hccl_wrapper_identity,
)
from mindie_agent.profiler.sources.events import Event, structure_event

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
MAPPING_RULES = dict.fromkeys(EVENT_BLOCKS, "cann_op_taxonomy") | {
    "Comm": "hccl_communication_op",
    "SDMA": "cann_op_taxonomy",
    "Host_Gap": "stream_idle_gap",
    "Unclassified": "residual_unmapped",
}
_BLOCK_BY_FAMILY: dict[CannOpFamily, str] = {
    "GEMM_FFN": "Unclassified",
    "Attention_MLA_LinearAttn": "Attention",
    "MoE_GMM": "MoE",
    "MoE_MC2": "MoE",
    "MoE_Routing": "MoE",
    "Norm_Quant": "Norm",
    "HCCL_Comm": "Comm",
    "Copy_Layout": "Copy_Layout",
    "SDMA": "SDMA",
    "Framework_Overhead": "Unclassified",
}
# Some ABI spellings are exact registry aliases. Map the declared ABI family
# when B0a's prefix taxonomy has no entry for either capture label.
_REGISTERED_FAMILIES: dict[str, CannOpFamily] = {
    "matrix": "GEMM_FFN",
    "attention": "Attention_MLA_LinearAttn",
    "linear_attention": "Attention_MLA_LinearAttn",
    "mla": "Attention_MLA_LinearAttn",
    "mla_prolog": "Attention_MLA_LinearAttn",
    "sparse_indexer": "Attention_MLA_LinearAttn",
    "recurrent": "Attention_MLA_LinearAttn",
    "cache_store": "Attention_MLA_LinearAttn",
    "sharedkv": "Attention_MLA_LinearAttn",
    "grouped_moe": "MoE_GMM",
    "moe_transport": "MoE_MC2",
    "moe_routing": "MoE_Routing",
    "collectives": "HCCL_Comm",
    "norm": "Norm_Quant",
    "quant": "Norm_Quant",
    "hyper_connections": "Norm_Quant",
    "vector": "Copy_Layout",
    "layout": "Copy_Layout",
    "rotary": "Copy_Layout",
}

_FOLD_RE = re.compile(r"[^a-z0-9]+")
_ATTENTION_REPORT_PREFIXES = ("dynamicblockquant", "tritonrope", "rotarymul", "ropewithsincoscache",
                              "roepwithsincoscache", "rotarypositionembedding")
_QUANT_COPY_PREFIXES = ("dynamicquant", "dynamicmxquant", "ascendquant", "quantize", "dequant")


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
    cann_family: CannOpFamily | None = None
    is_hccl_aicpu_shadow: bool = False


def event_comm_role(event: Event) -> CommEventRole:
    """Resolve communication from the original evidence or a classified shadow."""
    if event.is_hccl_aicpu_shadow:
        return "hccl_aicpu_schedule_shadow"
    return classify_comm_event_role(
        name=event.name, op_type=event.op_type, core=event.core, table=event.table,
        transport=str(event.locator.get("transport") or ""),
    )


def collective_event_name(event: Event) -> str:
    wrapper = event.locator.get("hccl_wrapper")
    name = wrapper.get("name") if isinstance(wrapper, dict) else None
    return name if isinstance(name, str) else event.name


def collective_event_binding(event: Event) -> tuple[str, str | None, int | None]:
    operation, _, embedded_group = collective_event_name(event).partition("@")
    group = event.locator.get("group_name") or embedded_group
    normalized_group = event.locator.get("hccl_group_name")
    if not group and normalized_group and normalized_group != parse_hccl_wrapper_identity(operation)[0]:
        group = normalized_group
    sequence = event.locator.get("hccl_op_seq")
    return operation, group if isinstance(group, str) and group else None, sequence if type(sequence) is int else None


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
    if is_aicpu:
        return "aicpu"
    if is_comm or "communication" in folded_core or "hccl" in folded_core:
        return "hccl"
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

    folded_core = fold_text(core)
    folded_task_type = fold_text(task_type)
    tokens = (fold_text(op_type).removeprefix("aclnn"), fold_text(name).removeprefix("aclnn"))
    role = classify_comm_event_role(name=name, op_type=op_type, core=core, table=table, transport=transport)
    if role == "hccl_aicpu_schedule_shadow":
        return Classification(
            block="Unclassified", mapping_rule="hccl_aicpu_schedule_shadow",
            execution_engine="aicpu", bound_family="unknown", is_comm=False, is_aicpu=True,
            cann_family="HCCL_AICPU_Sched", is_hccl_aicpu_shadow=True,
        )
    is_comm = role == "physical_comm"
    taxonomy_type = "SDMA" if "sdma" in folded_core + folded_task_type else op_type
    family = classify_cann_op(name, taxonomy_type).family
    if (family == "HCCL_Comm" and not is_comm
            and any(token == "broadcast" or token.startswith("broadcastto") for token in tokens)
            and not any(token.startswith(("hcom", "hccl")) for token in tokens)):
        family = "Copy_Layout"
    if family is None:
        template = resolve_captured_signature(DEFAULT_ABI_REGISTRY, name=name, op_type=op_type)
        if template is not None:
            family = classify_cann_op(template.abi_id).family or _REGISTERED_FAMILIES.get(template.family)
    is_aicpu = family == "HCCL_AICPU_Sched" or any(
        "aicpu" in fold_text(value) for value in (name, op_type, core, task_type)
    )
    if is_comm and family is None:
        family = "HCCL_AICPU_Sched" if is_aicpu else "HCCL_Comm"
    block = "Unclassified"
    if family is not None and family in _BLOCK_BY_FAMILY:
        block = _BLOCK_BY_FAMILY[family]
    if is_comm and (family not in {"MoE_MC2", "SDMA"} or table.upper() == "COMMUNICATION_OP"):
        block = "Comm"
    elif family in {"Norm_Quant", "Copy_Layout"} and any(
        token.startswith(_ATTENTION_REPORT_PREFIXES) for token in tokens
    ):
        block = "Attention"
    elif family == "Norm_Quant" and any(token.startswith(_QUANT_COPY_PREFIXES) for token in tokens):
        block = "Copy_Layout"
    rule = MAPPING_RULES[block]
    return Classification(
        block=block,
        mapping_rule=rule,
        execution_engine="sdma" if family == "SDMA" else _execution_engine(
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
        cann_family=family,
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
_PATTERN_BLOCKS: dict[tuple[str, ...], str] = {pattern: block for block, pattern in _PATTERNS}
_PATTERN_LENGTHS = {
    end: tuple(dict.fromkeys(len(pattern) for _, pattern in _PATTERNS if pattern[-1] == end))
    for end in {pattern[-1] for _, pattern in _PATTERNS}
}
_FAMILIES = (
    "batchmatmul", "matmul", "softmax", "reducemean", "rsqrt",
    "swiglu", "geglu", "silu", "swish", "gelu", "pow", "add", "mul",
)


def operator_family(event) -> str:
    return _operator_family(event.op_type, event.name)


@lru_cache(maxsize=4096)
def _operator_family(op_type: str, name: str) -> str:
    for value in (op_type, name):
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


def _finalize_pending(member: Event) -> Event:
    if member.block == "Unclassified" and not member.is_hccl_aicpu_shadow and not member.in_ffn_pattern and (
        operator_family(member) in {"matmul", "mul"}
        or classify_cann_op(member.name, member.op_type).family == "GEMM_FFN"
    ):
        member.in_ffn_pattern = True
    return member


def classify_ordered(events: Iterable[Event]) -> Iterator[Event]:
    """Classify a chronological stream with bounded operator-pattern lookahead."""
    pending: deque[Event] = deque()
    compute_pending: deque[tuple[Event, str]] = deque(maxlen=10)
    for event in events:
        result = classify_event(
            name=event.name, op_type=event.op_type, task_type=event.task_type,
            core=event.core, table=event.table,
            transport=str(event.locator.get("transport") or ""),
        )
        event.block = "Copy_Layout" if result.block == "SDMA" else result.block
        event.mapping_rule = result.mapping_rule
        event.execution_engine = result.execution_engine
        event.bound_family = result.bound_family
        event.is_comm = result.is_comm
        event.is_aicpu = result.is_aicpu
        event.is_hccl_aicpu_shadow = result.is_hccl_aicpu_shadow
        event.in_ffn_pattern = False
        pending.append(event)
        # An embedding can be a Gather classified as Copy_Layout. Treat it
        # as a boundary so the next attention never claims the previous LM head.
        if event.is_comm or (event.block == "Copy_Layout" and compute_pending
                             and structure_event(event, 0, block=event.block).role == "embedding"):
            compute_pending.clear()
            while pending:
                yield _finalize_pending(pending.popleft())
            continue
        if event.block != "Copy_Layout" and not event.is_hccl_aicpu_shadow:
            family_now = operator_family(event)
            compute_pending.append((event, family_now))
            for size in _PATTERN_LENGTHS.get(family_now, ()):
                if size > len(compute_pending):
                    continue
                tail = [compute_pending[index] for index in range(-size, 0)]
                block = _PATTERN_BLOCKS.get(tuple(family for _, family in tail))
                if block is None:
                    continue
                region = tail
                if block == "Attention":
                    region = list(reversed(list(compute_pending)[:-size]))
                    projections = []
                    for previous, family in region:
                        if (family != "matmul" or previous.block not in {"Attention", "Unclassified"}
                                or previous.in_ffn_pattern):
                            break
                        projections.append((previous, family))
                    region = projections + tail
                for member, _ in region:
                    if member.in_ffn_pattern:
                        continue
                    if block == "FFN" and member.block == "Unclassified":
                        member.in_ffn_pattern = True
                    elif block != "FFN" and member.block == "Unclassified":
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


def apply(events: list[Event]) -> None:
    """Classify events in place without reordering the caller's list."""
    for _ in classify_ordered(sorted(events, key=lambda event: (event.start_ns, event.end_ns))):
        pass
