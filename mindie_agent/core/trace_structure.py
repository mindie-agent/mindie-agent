# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recognize layer cycles and forward boundaries in normalized Ascend launches."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from heapq import heappop, heappush, heappushpop
from itertools import pairwise
from math import prod
from typing import Literal, NamedTuple

from mindie_agent.contracts.abi_derivation import derive_captured_abi_invocation
from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.contracts.trace_structure import (
    ComponentScope,
    DetectedForward,
    StructureReason,
    TraceStructure,
)

Component = Literal["backbone", "draft", "vision"]
Endpoint = Literal["lm_head", "pp_send", "step_marker"]
LayerTiming = tuple[int, dict[str, int]]


class StepMarker(NamedTuple):
    step: int
    start_ns: int
    end_ns: int


@dataclass(frozen=True, slots=True)
class StructureEvent:
    row_index: int
    start_ns: int
    end_ns: int
    native_type: str
    role: str
    stream_id: str = ""
    device_id: str = ""
    model_id: str | None = None
    input_width: int = 0
    output_width: int = 0
    weight: tuple[int, ...] = ()
    vocab_width: int = 0
    block: str = "Unclassified"
    output_rows: int | None = None


_MIXERS = {"attention", "gdn", "kda"}
_KDA_MIXERS = {
    "recurrentkda", "fusedrecurrentkda", "chunkkda", "chunkkdafwd", "chunkkdafwdv2", "chunkkdafwdfinalize",
}
CATEGORICAL_PREPARE_MASS = "_categorical_prepare_mass_kernel"
CATEGORICAL_SAMPLER_KERNELS = frozenset({
    CATEGORICAL_PREPARE_MASS, "_categorical_sample_kernel",
})
_STATIC_SUPERKERNEL = re.compile(
    r"^sk_[0-9]+_full_model_start_static_kernel_([^_]+)_.*?_end_static_kernel_([^_]+)_", re.IGNORECASE,
)


@lru_cache(maxsize=4096)
def _launch_role(op_type: str, name: str) -> str:
    signature = resolve_captured_signature(DEFAULT_ABI_REGISTRY, op_type=op_type, name=name)
    family = signature.family if signature else None
    abi = signature.abi_id.casefold() if signature else ""
    native_type = name if op_type.casefold() in {"", "n/a"} else op_type
    native = re.sub("[^a-z0-9]", "", native_type.casefold()).removeprefix("aclnn")
    if name.casefold() in CATEGORICAL_SAMPLER_KERNELS or native_type.casefold() in CATEGORICAL_SAMPLER_KERNELS:
        return "sampling"
    if any(token in name.casefold() for token in ("patch_embed", "patchembed", "vision_embedding")):
        return "vision"
    if family == "embedding" or native == "embedding" or re.match(r"^aclnn(?:op)?embedding(?:_|$)", name.casefold()):
        return "embedding"
    if (native in _KDA_MIXERS or abi.removeprefix("aclnn") in _KDA_MIXERS
            or re.sub("[^a-z0-9]", "", name.casefold()).removeprefix("aclnn") in _KDA_MIXERS
            or abi.rsplit(".", 1)[-1] in {"chunk_kda", "npu_chunk_kda_fwd"}):
        return "kda"
    if native in {
        "chunkfwdo", "chunkgateddeltarule", "chunkgateddeltarulefwd",
        "recurrentgateddeltarule", "fusedrecurrentgateddeltarule",
    } and ("delta" in abi or "delta" in native):
        return "gdn"
    if native == "fusedlightningindexermanage":
        return "auxiliary"
    if native == "fusedscattercopysparseflashattention":
        return "attention"
    if not any(word in native for word in ("metadata", "prepare", "prolog", "grad", "backward")) and (
        (signature and family in {"attention", "mla", "sharedkv"} and any(
            slot.name in {"attention_out", "attention_out_out", "attn_out"}
            for slot in signature.outputs
        ))
        or native.startswith((
            "fusedinferattention", "flashattention", "promptflashattention",
            "increflashattention", "sparseflashattention", "kvquantsparseflashattention",
            "mixedquantsparseflashmla", "pagedattention", "sparseattnsharedkv", "flashmla",
        ))
        or (re.match(r"^(?:_Z\d+)?kernel_MqsmlaKernel(?:___call__\w*|$)", op_type)
            and classify_cann_op(name, op_type).family == "Attention_MLA_LinearAttn")
    ):
        return "attention"
    if (
        signature and family == "moe_transport"
        and {slot.name for slot in signature.inputs} >= {"weight1", "weight2", "expert_idx"}
        and any(slot.role == "activation" for slot in signature.outputs)
    ) or (
        "swiglu" in native
        or native in {"gelu", "fastgelu", "geglu", "silu", "siluandmul"}
        or family == "grouped_moe"
        or "moedistributecombine" in native
        or (signature and family == "moe_routing"
            and any(slot.name == "unpermuted_tokens" for slot in signature.outputs))
    ):
        return "ffn"
    if family in {"matrix", "linear"} or re.fullmatch(
        r"(?:quant|weightquant)?(?:batch)?matmul(?:v[0-9]+)?|gemm", native,
    ):
        return "matrix"
    if family == "super_kernel" or native == "superkernel":
        return "opaque"
    if abi in {"hcclsend", "hcclreceive"} or native in {"hcomsend", "hcomreceive"}:
        return "send" if "send" in abi + native else "receive"
    if "fainfer" in native and signature is None:
        return "unresolved_mixer"
    return "auxiliary"


@lru_cache(maxsize=1024)
def _shape(raw_shape: str) -> tuple[int, ...]:
    axes = raw_shape.strip(' "[]').split(",", 32)
    if all(axis.strip().isascii() and axis.strip().isdigit() and len(axis.strip()) <= 19 for axis in axes):
        dims = tuple(map(int, axes))
        if all(dims):
            return dims
    return ()


@lru_cache(maxsize=512)
def _packed_weight(op_type: str, name: str, descriptors: tuple[str, ...]) -> tuple[int, ...]:
    invocation = derive_captured_abi_invocation(
        op_type=op_type, name=name, input_shapes=descriptors[0], input_dtypes=descriptors[1],
        input_formats=descriptors[2], output_shapes=descriptors[3], output_dtypes=descriptors[4],
        output_formats=descriptors[5],
    )
    return next((arg.shape for arg in invocation.inputs if arg.role == "weight" and arg.shape), ())


def _fused_feed_forward(
    inputs: tuple[tuple[int, ...], ...], outputs: frozenset[tuple[int, ...]], tokens: int, hidden: int,
) -> bool:
    for shape in outputs:
        if len(shape) != 2:
            continue
        rows, intermediate = shape
        expanded = rows, 2 * intermediate
        if expanded not in outputs or shape not in inputs:
            continue
        if (rows == tokens and intermediate > hidden
                and (hidden, intermediate) in inputs and (expanded[-1], hidden) in inputs):
            return True
        # Routed experts expose grouped weights and dispatch-row intermediates.
        if (rows, hidden) in outputs and any(
            len(weight) == 3 and weight[1:] == (hidden, expanded[-1])
            and (weight[0], intermediate, hidden) in inputs
            for weight in inputs
        ):
            return True
    return False


@lru_cache(maxsize=2048)
def _superkernel_structure(
    name: str, input_shapes: str, input_dtypes: str, output_shapes: str,
) -> tuple[str, int, int]:
    """Recover layer evidence from the constituents exposed by the static export."""
    endpoints = _STATIC_SUPERKERNEL.match(name)
    if endpoints is None:
        return "opaque", 0, 0
    first, last = map(str.casefold, endpoints.groups())
    if first in {"swiglu", "dequantswigluquant"} or last.startswith("moedistributecombine"):
        return "ffn", 0, 0
    if first in {"recurrentgateddeltarule", "fusedrecurrentgateddeltarule"}:
        return "gdn", 0, 0
    if first not in {"cast", "matmulv3", "sigmoid"}:
        return "opaque", 0, 0
    inputs = tuple(map(_shape, input_shapes.strip('" ').split(";")))
    outputs = frozenset(map(_shape, output_shapes.strip('" ').split(";")))
    if first == "cast" and len(inputs) >= 2 and inputs[0] and len(inputs[1]) == 2:
        # The initial id cast is followed by a vocabulary gather in the same
        # launch. The export includes the gather's table and output.
        vocab, hidden = inputs[1]
        dtype = input_dtypes.strip('" ').partition(";")[0].casefold().removeprefix("dt_")
        if dtype in {"int32", "int64"} and vocab > hidden and (prod(inputs[0]), hidden) in outputs:
            return "embedding", hidden, vocab
    elif first in {"matmulv3", "sigmoid"}:
        for activation, weight in pairwise(inputs):
            if len(activation) != 2 or len(weight) != 2 or activation[-1] != weight[-1]:
                continue
            tokens, hidden = activation[0], weight[0]
            if (tokens, hidden) in outputs and _fused_feed_forward(inputs, outputs, tokens, hidden):
                return "ffn", hidden, 0
    return "opaque", 0, 0


@lru_cache(maxsize=2048)
def _geometry(
    role: str, op_type: str, name: str, descriptors: tuple[str, str, str, str, str, str],
) -> tuple[int, int, tuple[int, ...], int, int | None]:
    first, _, rest = descriptors[0].partition(";")
    input_shape = _shape(first)
    output_shape = _shape(descriptors[3].partition(";")[0])
    left = input_shape[-1] if input_shape else 0
    right = output_shape[-1] if output_shape else 0
    weight: tuple[int, ...] = ()
    vocab = 0
    if role == "matrix":
        weight = _shape(rest.partition(";")[0])
        if len(weight) > 2:
            weight = _packed_weight(op_type, name, descriptors)
    elif role == "embedding":
        dtype = descriptors[1].strip('" ').split(";", 2)
        if (len(input_shape) == 2 and left == right and _shape(rest.partition(";")[0])
                and len(dtype) > 1 and dtype[1].casefold().removeprefix("dt_") in {"int32", "int64"}):
            vocab = input_shape[0]
    output_rows = prod(output_shape[:-1]) if role in {"matrix", "embedding"} and len(output_shape) > 1 else None
    return left, right, weight, vocab, output_rows


def structure_event(
    *, row_index: int, start_ns: int, end_ns: int, op_type: str, name: str,
    descriptors: tuple[str, str, str, str, str, str], stream_id: str = "",
    device_id: str = "", model_id: str | None = None, block: str = "Unclassified",
) -> StructureEvent:
    """Project an exported launch without depending on profiler or sim readers."""
    native_type = name if op_type.casefold() in {"", "n/a"} else op_type
    role = _launch_role(op_type, name)
    left = right = vocab = 0
    output_rows = None
    weight: tuple[int, ...] = ()
    if role in {"embedding", "vision", "matrix", "receive"}:
        left, right, weight, vocab, output_rows = _geometry(role, op_type, name, descriptors)
    elif role == "sampling" and CATEGORICAL_PREPARE_MASS in (name.casefold(), native_type.casefold()):
        logits = _shape(descriptors[0].partition(";")[0])
        if len(logits) == 2:
            left = logits[-1]
    elif role == "opaque":
        role, right, vocab = _superkernel_structure(name, descriptors[0], descriptors[1], descriptors[3])
    return StructureEvent(row_index, start_ns, end_ns, native_type, role, stream_id, device_id,
                          model_id, left, right, weight, vocab, block, output_rows)


def _ordered(first: StructureEvent, second: StructureEvent) -> bool:
    return first.end_ns <= second.start_ns or bool(first.stream_id and first.stream_id == second.stream_id)


def _sampled_head(rows: list[StructureEvent], sampler_index: int) -> int | None:
    sampler = rows[sampler_index]
    for index in range(sampler_index - 1, -1, -1):
        head = rows[index]
        if head.role in _MIXERS or head.role == "ffn":
            break
        if head.role == "matrix":
            hidden, vocab = head.input_width, head.output_width
            if (0 < hidden < vocab == sampler.input_width and _ordered(head, sampler)
                    and head.weight in ((hidden, vocab), (vocab, hidden))):
                return index
            break
    return None


def _layer_groups(rows: list[StructureEvent]) -> list[list[int]]:
    groups: list[list[int]] = []
    significant_since_mixer = True
    for i, event in enumerate(rows):
        role = event.role
        if role in _MIXERS:
            if not significant_since_mixer:
                groups[-1].append(i)
            else:
                groups.append([i])
            significant_since_mixer = False
        elif role in {"ffn", "opaque", "send", "receive"} or (
            role == "matrix" and event.input_width and event.output_width
        ):
            significant_since_mixer = True
    return groups


def _has_layer_exit(mixer: StructureEvent, rows: list[StructureEvent], hidden: int) -> bool:
    expansion = 0
    opaque = False
    for event in rows:
        if not _ordered(mixer, event):
            continue
        if event.role == "ffn" and (not hidden or event.output_width in (0, hidden)):
            return True
        if event.role == "opaque":
            opaque = True
        if event.role != "matrix":
            continue
        left, right = event.input_width, event.output_width
        if hidden and right == hidden and left and (opaque or expansion in (left, 2 * left)):
            return True
        if left and right:
            expansion = right if left == hidden and right != hidden else 0
    return False


def _cycles(rows: list[StructureEvent], hidden: int) -> tuple[list[list[StructureEvent]], int]:
    groups = _layer_groups(rows)
    if not groups:
        return [], 0
    cycles = []
    for (index, group), right in zip(
        enumerate(groups), [*(group[0] for group in groups[1:]), len(rows)], strict=True,
    ):
        if _has_layer_exit(rows[group[-1]], rows[group[-1] + 1:right], hidden):
            cycles.append(rows[group[0] if index else 0:right])
    return cycles, len(groups)


@dataclass(slots=True)
class _Body:
    rows: list[StructureEvent]
    send_index: int | None = None
    vision: bool = False

    @property
    def hidden(self) -> int:
        return self.rows[0].output_width or self.rows[0].input_width

    @property
    def vocab(self) -> int:
        return self.rows[0].vocab_width

    def received_head(self) -> int | None:
        """Find a terminal vocabulary projection when the receive has no embedding."""
        if self.rows[0].role != "receive":
            return None
        for index in range(len(self.rows) - 1, 0, -1):
            head = self.rows[index]
            if head.role in _MIXERS or head.role == "ffn":
                return None
            if head.role == "matrix":
                break
        else:
            return None
        hidden, vocab = head.input_width, head.output_width
        if (not 0 < hidden < vocab or self.hidden not in (0, hidden)
                or head.weight not in ((hidden, vocab), (vocab, hidden))):
            return None
        # A shard can omit both the embedding and the receive tensor shape.
        # Require a final projection wider than the stage's hidden-input
        # projections, with a completed FFN after the last mixer.
        prior_width = 0
        mixer = None
        exit_rows: list[StructureEvent] = []
        for row in self.rows[:index]:
            if row.role == "matrix" and row.input_width == hidden:
                prior_width = max(prior_width, row.output_width)
            if row.role in _MIXERS:
                mixer = row
                exit_rows.clear()
            elif mixer is not None:
                exit_rows.append(row)
        if 0 < prior_width < vocab and mixer is not None and _has_layer_exit(mixer, exit_rows, hidden):
            return index
        return None


@dataclass(slots=True)
class _DeviceScan:
    queue: list[tuple[int, int, StructureEvent]] = field(default_factory=list)
    body: _Body | None = None
    loose: list[StructureEvent] = field(default_factory=list)
    loose_cycle_found: bool = False
    step_index: int = 0
    step_rows: list[StructureEvent] = field(default_factory=list)
    step_has_forward: bool = False


class StructureDetector:
    """Stream one capture's rows. Keep CSV ordinals through timestamp reordering."""

    def __init__(self, markers: Iterable[StepMarker] = ()) -> None:
        self.markers = tuple(sorted(markers, key=lambda marker: marker.start_ns))
        self.devices: dict[str, _DeviceScan] = defaultdict(_DeviceScan)
        self.types: set[str] = set()
        self._forwards: list[tuple[DetectedForward, tuple[bool, int, int, int]]] = []
        self._scopes: dict[tuple[bool, int, int, int], int] = {}
        self._timings: dict[tuple[bool, int, int, int], tuple[LayerTiming, ...]] = {}
        self.layer_timings: tuple[LayerTiming, ...] = ()
        self._unclosed_body = False

    def add(self, event: StructureEvent) -> None:
        if event.end_ns <= event.start_ns:
            return
        if len(self.types) < 2:
            self.types.add(event.native_type)
        device = self.devices[event.device_id]
        row = event.start_ns, event.row_index, event
        if len(device.queue) == 256:
            self._consume(device, heappushpop(device.queue, row)[-1])
        else:
            heappush(device.queue, row)

    def _consume(self, device: _DeviceScan, event: StructureEvent) -> None:
        while device.step_index < len(self.markers):
            marker = self.markers[device.step_index]
            if event.start_ns < marker.end_ns:
                break
            self._finish_step(device, marker)
        if device.step_index < len(self.markers):
            marker = self.markers[device.step_index]
            if marker.start_ns <= event.start_ns and event.end_ns <= marker.end_ns:
                device.step_rows.append(event)

        role = event.role
        body = device.body
        # Geometry-free gathers or receives can occur inside a live body.
        starts_body = (
            role == "vision"
            or (role == "embedding" and (event.vocab_width or body is None or not body.vocab))
            or (role == "receive" and (
                body is None or body.send_index is not None or body.received_head() is not None
            ))
        )
        if starts_body:
            self._finish_body(device)
            self._finish_loose(device)
            device.loose.clear()
            device.body = _Body([event], vision=role == "vision")
            return

        if body is None:
            if not device.loose_cycle_found:
                if role in _MIXERS:
                    device.loose = [event]
                elif device.loose:
                    device.loose.append(event)
                    if role == "ffn":
                        self._finish_loose(device)
            return

        body.rows.append(event)
        if role == "matrix" and body.vocab and (
            (event.input_width, event.output_width) == (body.hidden, body.vocab)
            and event.weight in {(body.hidden, body.vocab), (body.vocab, body.hidden)}
        ):
            self._close_body(device, body, body.rows, "lm_head")
            device.body = None
        elif role == "sampling" and event.input_width and (
            (head_index := _sampled_head(body.rows, len(body.rows) - 1)) is not None
        ):
            head = body.rows[head_index]
            if body.hidden in (0, head.input_width):
                self._close_body(device, body, body.rows[:head_index + 1], "lm_head",
                                 hidden=head.input_width, vocab=head.output_width)
                device.body = None
        elif role == "send":
            body.send_index = len(body.rows) - 1
        elif role in _MIXERS:
            body.send_index = None

    def _finish_body(self, device: _DeviceScan) -> None:
        body = device.body
        if body is not None:
            if body.send_index is not None:
                self._close_body(device, body, body.rows[:body.send_index + 1], "pp_send")
            elif (head_index := body.received_head()) is not None:
                head = body.rows[head_index]
                self._close_body(device, body, body.rows[:head_index + 1], "lm_head",
                                 hidden=head.input_width, vocab=head.output_width)
            else:
                self._record(body.rows, body.hidden, body.vocab, body.vision)
            device.body = None

    def _close_body(
        self, device: _DeviceScan, body: _Body, rows: list[StructureEvent], endpoint: Endpoint,
        *, hidden: int | None = None, vocab: int | None = None,
    ) -> None:
        forward = self._record(rows, hidden or body.hidden, vocab or body.vocab, body.vision, endpoint)
        if forward is not None and forward.complete and not body.vision and device.step_rows:
            marker = self.markers[device.step_index]
            device.step_has_forward |= marker.start_ns <= forward.start_ns and forward.end_ns <= marker.end_ns

    def _finish_loose(self, device: _DeviceScan) -> None:
        if device.loose and _has_layer_exit(device.loose[0], device.loose[1:], 0):
            self._record(device.loose, 0, 0, False)
            device.loose.clear()
            device.loose_cycle_found = True

    def _finish_step(self, device: _DeviceScan, marker: StepMarker) -> None:
        # A native marker bounds a step. Within it, explicit forward endpoints
        # can already distinguish the backbone from a draft or vision pass.
        self._finish_body(device)
        rows = device.step_rows
        if rows and not device.step_has_forward:
            opening = rows[0]
            hidden = opening.output_width if opening.role in {"embedding", "receive", "vision"} else 0
            sampler = next((i for i, row in enumerate(rows) if row.role == "sampling" and row.input_width), None)
            head_index = _sampled_head(rows, sampler) if sampler is not None else None
            if head_index is not None:
                head = rows[head_index]
                self._record(
                    rows[:head_index + 1], head.input_width, head.output_width, opening.role == "vision", "lm_head",
                )
            else:
                self._record(rows, hidden, opening.vocab_width, opening.role == "vision", "step_marker", marker=marker)
        self._finish_loose(device)
        device.loose.clear()
        device.step_rows = []
        device.step_has_forward = False
        device.step_index += 1

    def _record(
        self, rows: list[StructureEvent], hidden: int, vocab: int, vision: bool, endpoint: Endpoint | None = None,
        *, marker: StepMarker | None = None,
    ) -> DetectedForward | None:
        if any(row.role == "unresolved_mixer" for row in rows):
            self._unclosed_body = True
            return None
        cycles, mixer_count = _cycles(rows, hidden)
        if not cycles:
            return None
        depth = len(cycles)
        self._unclosed_body |= endpoint is None and rows[0].role in {"embedding", "receive", "vision"}
        complete = endpoint is not None and depth == mixer_count
        key = (vision, depth, hidden, vocab)
        self._scopes[key] = self._scopes.get(key, 0) + complete
        if key not in self._timings:
            self._timings[key] = tuple(_layer_timing(cycle) for cycle in cycles)
        if endpoint is not None:
            forward = DetectedForward(
                marker.start_ns if marker else rows[0].start_ns,
                marker.end_ns if marker else max(row.end_ns for row in rows),
                tuple(sorted(row.row_index for row in rows)),
                depth, "vision" if vision else "backbone", endpoint,
                tuple(sorted({row.model_id for row in rows if row.model_id is not None})), complete,
                lm_head_rows=rows[-1].output_rows if endpoint == "lm_head" else None,
            )
            self._forwards.append((forward, key))
            return forward
        return None

    def finish(self) -> TraceStructure:
        for device in self.devices.values():
            while device.queue:
                self._consume(device, heappop(device.queue)[-1])
            self._finish_body(device)
            if device.step_rows:
                self._finish_step(device, self.markers[device.step_index])
            self._finish_loose(device)

        keys = [key for key, count in self._scopes.items() if count] or list(self._scopes)
        if keys:
            primary = max(keys, key=lambda key: (not key[0], key[1], self._scopes[key], key[2]))
            # Incomplete fragments carry depth evidence when the capture has
            # no complete body for that component.
            vision_scope = max(
                (key for key in self._scopes if key[0]),
                key=lambda key: (self._scopes[key] > 0, key[1]), default=None,
            )
            keys = [key for key, count in self._scopes.items() if count or key in (primary, vision_scope)]

            def component(key: tuple[bool, int, int, int]) -> Component:
                if key[0]:
                    return "vision"
                return "backbone" if key[1] == primary[1] else "draft"

            scopes = tuple(
                ComponentScope(component(key), key[1], self._scopes[key], key == primary, key[2] or None, key[3] or None)
                for key in sorted(keys, key=lambda key: (key != primary, component(key), -key[1], key[2:]))
            )
            forwards = tuple(sorted(
                (replace(forward, component=component(key))
                 for forward, key in self._forwards),
                key=lambda forward: (forward.start_ns, forward.row_indices[0]),
            ))
            self.layer_timings = self._timings[primary]
        else:
            scopes, forwards = (), ()
        if not self.types:
            reason: StructureReason = "empty_trace"
        elif len(self.types) == 1:
            reason = "single_operator_only"
        elif not scopes:
            reason = "incomplete_capture" if self._unclosed_body else "no_complete_layer"
        elif self._unclosed_body or self._forwards:
            reason = "incomplete_capture"
        else:
            reason = "no_step_markers"
        return summarize_structure(scopes, forwards, len({marker.step for marker in self.markers}) or None, reason)


def _layer_timing(cycle: list[StructureEvent]) -> LayerTiming:
    blocks: Counter[str] = Counter()
    for event in cycle:
        blocks[event.block] += event.end_ns - event.start_ns
    return max(event.end_ns for event in cycle) - cycle[0].start_ns, dict(blocks)


def summarize_structure(
    components: tuple[ComponentScope, ...], forwards: tuple[DetectedForward, ...],
    native_step_count: int | None, reason: StructureReason,
) -> TraceStructure:
    primary = next((scope for scope in components if scope.is_primary), None)
    layer_count = primary.layer_count if primary else None
    forward_count = sum(forward.complete for forward in forwards)
    step_source: Literal["native_marker", "inferred_forwards", "none"]
    if native_step_count is not None:
        step_count, step_source = native_step_count, "native_marker"
    elif primary is not None and primary.forward_count:
        step_count = primary.forward_count
        step_source = "inferred_forwards"
    else:
        step_count, step_source = None, "none"
    return TraceStructure(
        layer_count, step_count, step_source, forward_count, components, forwards,
        reason if layer_count is None or step_count is None else None,
    )


def detect_structure(
    events: Iterable[StructureEvent], markers: Iterable[StepMarker] = (),
    *, layer_timings: list[LayerTiming] | None = None,
) -> TraceStructure:
    """Detect complete forwards and partial layer evidence in one capture."""
    detector = StructureDetector(markers)
    for event in events:
        detector.add(event)
    result = detector.finish()
    if layer_timings is not None:
        layer_timings.extend(detector.layer_timings)
    return result
